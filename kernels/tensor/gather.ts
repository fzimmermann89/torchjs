/** Indexing with integer arrays. */
import { kernelHead, perDevice, run } from '../backend/device.ts'
import { wgslType } from './dtype.ts'
import { META_INPUTS, broadcastShapes, cast, eq, remainder, stridedMeta, stridedPositions } from './map.ts'
import { contract } from './reduce.ts'
import { MAX_RANK, Tensor, keep, record, tensor } from './tensor.ts'
import { arange, normalizeDim, reshape, unflatten, unsqueeze } from './views.ts'

/** Integer positions along a dimension: a tensor of dtype `int32`, or values on the host. */
export type Indices = Tensor | Int32Array | readonly number[]

/** `indices` as an `int32` tensor. */
const asIndexTensor = (indices: Indices): Tensor => (indices instanceof Tensor ? indices : tensor(Int32Array.from(indices)))

/** `indices` as an array on the host. A tensor has to have been created from host data. */
function hostIndices(indices: Indices): Int32Array {
  if (!(indices instanceof Tensor)) return Int32Array.from(indices)
  if (!indices.host) throw new Error('This operation needs indices that were created from host data')
  return indices.host
}

/**
 * Values of `x` at the positions `indices` along `dim`, as `torch.take_along_dim`:
 * `out[..., j, ...] = x[..., indices[..., j, ...], ...]`.
 *
 * `indices` has the rank of `x` and broadcasts with it in all other dimensions. Negative indices count from the end;
 * indices out of range are not checked. Differentiable with respect to `x`.
 *
 * @param x - Tensor to read from.
 * @param indices - Positions along `dim`, as `int32`.
 * @param dim - Dimension to index.
 * @returns The values, with the size of `indices` along `dim`.
 */
export function takeAlongDim(x: Tensor, indices: Tensor, dim: number): Tensor {
  const d = normalizeDim(dim, x.rank)
  const shape = broadcastShapes(x.shape.with(d, 1), indices.shape)
  const out = Tensor.empty(shape, x.dtype)
  const base = x.view(x.shape.with(d, 1), x.strides.with(d, 0), x.offset)
  const extra = META_INPUTS + 2 * (MAX_RANK + 1)
  const wgsl = (): string => `
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<${wgslType(x.dtype)}>;
@group(0) @binding(2) var<storage, read> J: array<i32>;
@group(0) @binding(3) var<storage, read_write> O: array<${wgslType(x.dtype)}>;`)}
  ${stridedPositions(2, META_INPUTS)}
  var j = J[p1];
  if (j < 0) { j += M[${extra + 1}]; }
  O[i] = X[p0 + j * M[${extra}]];
}`
  const meta = stridedMeta(shape, [base, indices], 2)
  meta.set([x.strides[d], x.shape[d]], extra)
  run(
    `take:${x.dtype}`,
    wgsl,
    meta,
    [{ buffer: x.storage.buffer }, { buffer: indices.storage.buffer }, { buffer: out.storage.buffer, write: true }],
    out.size,
  )
  base.dispose()
  return record(
    out,
    [x],
    (g) => {
      const labels = shape.map((_, k) => `d${k}`)
      const selects = cast(eq(unsqueeze(remainder(indices, x.shape[d]), -1), arange(x.shape[d])), g.dtype)
      const indexLabels = [...labels.slice(labels.length - indices.rank), 'source']
      return [contract([labels, indexLabels], labels.with(d, 'source'), [g, selects])]
    },
    [indices],
  )
}

/**
 * The slices of `x` at `indices` along `dim`, as `torch.index_select`.
 *
 * Indices with more than one dimension replace `dim` by their dimensions, which PyTorch does not allow. Negative
 * indices count from the end. Differentiable with respect to `x`; the adjoint is `indexAdd`.
 *
 * @param x - Tensor to read from.
 * @param dim - Dimension to index.
 * @param indices - Positions along `dim`.
 */
export function indexSelect(x: Tensor, dim: number, indices: Indices): Tensor {
  const d = normalizeDim(dim, x.rank)
  const index = asIndexTensor(indices)
  const flat = reshape(index, [index.size, ...new Array<number>(x.rank - 1 - d).fill(1)])
  let out = takeAlongDim(x, flat, d)
  if (index.rank !== 1) out = unflatten(out, d, index.shape)
  // indices that are not known on the host keep the gradient of `takeAlongDim`
  if (!index.host) return out
  return record(out, [x], (g) => [indexAdd(index.rank === 1 ? g : reshape(g, x.shape.with(d, index.size)), d, index, x.shape[d])], [index])
}

/** The tensors of `segment` by index array and target size. */
const segments = perDevice(() => new WeakMap<Int32Array, Map<number, [Tensor, Tensor]>>())
/** The last segments by the values of their indices, for callers that create the same index array again. */
const recentSegments = perDevice(() => new Map<string, { indices: Int32Array; segment: [Tensor, Tensor] }>())
/** Number of entries of `recentSegments`. */
const MAX_RECENT = 16

/**
 * Stable counting sort.
 *
 * @param buckets - Bucket of each element.
 * @param count - Number of buckets.
 * @returns The indices of the elements ordered by bucket, and where each bucket starts in that order, with the number
 *   of elements as last entry.
 */
export function bucketOrder(buckets: ArrayLike<number>, count: number): [order: Int32Array<ArrayBuffer>, start: Int32Array<ArrayBuffer>] {
  const start = new Int32Array(count + 1)
  for (let i = 0; i < buckets.length; i++) start[buckets[i] + 1]++
  for (let b = 0; b < count; b++) start[b + 1] += start[b]
  const next = start.slice(0, count)
  const order = new Int32Array(buckets.length)
  for (let i = 0; i < buckets.length; i++) order[next[buckets[i]]++] = i
  return [order, start]
}

/** Positions of the source elements ordered by target index, and where each target starts in that order. */
function segment(indices: Int32Array, size: number): [order: Tensor, start: Tensor] {
  let bySize = segments().get(indices)
  if (!bySize) segments().set(indices, (bySize = new Map()))
  let cached = bySize.get(size)
  if (cached) return cached
  const recent = recentSegments()
  const key = `${size}:${indices.length}:${indices.reduce((hash, i) => Math.imul(hash ^ i, 16777619), 0x811c9dc5)}`
  const same = recent.get(key)
  if (same?.indices.every((i, j) => i === indices[j])) {
    cached = same.segment
  } else {
    const [order, start] = bucketOrder(
      indices.map((i) => (i < 0 ? i + size : i)),
      size,
    )
    cached = keep([tensor(order.length ? order : new Int32Array(1)), tensor(start)])
    recent.set(key, { indices, segment: cached })
    if (recent.size > MAX_RECENT) recent.delete(recent.keys().next().value!)
  }
  bySize.set(size, cached)
  return cached
}

/**
 * Sum the slices of `source` along `dim` into a tensor of `size` along `dim`: slice `j` is added to slice `indices[j]`
 * of zeros. Adjoint of `indexSelect`.
 *
 * Indices may repeat, and their slices add up. The indices have to be known on the host: an array, or a tensor created
 * from host data. Differentiable with respect to `source`.
 *
 * @param source - Tensor whose slices are summed.
 * @param dim - Dimension of the slices.
 * @param indices - Target position of each slice of `source`, one-dimensional. Negative positions count from the end.
 * @param size - Size of the result along `dim`.
 * @throws If the number of indices is not the size of `source` along `dim`, or if a tensor of indices was not created
 *   from host data.
 */
export function indexAdd(source: Tensor, dim: number, indices: Indices, size: number): Tensor {
  const d = normalizeDim(dim, source.rank)
  const host = hostIndices(indices)
  if (host.length !== source.shape[d]) throw new Error(`Got ${host.length} indices for ${source.shape[d]} slices`)
  const [order, start] = segment(host, size)
  const shape = source.shape.with(d, size)
  const out = Tensor.empty(shape, source.dtype)
  const base = source.view(shape, source.strides.with(d, 0), source.offset)
  const extra = META_INPUTS + MAX_RANK + 1
  const stride = shape.slice(d + 1).reduce((a, b) => a * b, 1)
  const wgsl = (): string => `
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<${wgslType(source.dtype)}>;
@group(0) @binding(2) var<storage, read> order: array<i32>;
@group(0) @binding(3) var<storage, read> start: array<i32>;
@group(0) @binding(4) var<storage, read_write> O: array<${wgslType(source.dtype)}>;`)}
  ${stridedPositions(1, META_INPUTS)}
  let t = (i / M[${extra + 1}]) % M[${extra + 2}];
  var acc = ${wgslType(source.dtype)}();
  for (var q = start[t]; q < start[t + 1]; q++) { acc += X[p0 + order[q] * M[${extra}]]; }
  O[i] = acc;
}`
  const meta = stridedMeta(shape, [base], 3)
  meta[3] = 0
  meta.set([source.strides[d], stride, size], extra)
  run(
    `indexAdd:${source.dtype}`,
    wgsl,
    meta,
    [{ buffer: source.storage.buffer }, { buffer: order.storage.buffer }, { buffer: start.storage.buffer }, { buffer: out.storage.buffer, write: true }],
    out.size,
  )
  base.dispose()
  return record(out, [source], (g) => [indexSelect(g, d, indices)], indices instanceof Tensor ? [indices] : [])
}
