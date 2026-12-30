/** Views, indexing, creation and joining of tensors. */
import { kernelHead, perDevice, run } from '../backend/device.ts'
import { isFloating, promote, toComplex, wgslCast, wgslType } from './dtype.ts'
import type { DType, Scalar } from './dtype.ts'
import { indexSelect } from './gather.ts'
import { META_INPUTS, broadcastShapes, broadcastStrides, cast, contiguous, copy, stridedMeta, stridedPositions } from './map.ts'
import { MAX_RANK, Tensor, contiguousStrides, keep, record, sizeOf, tensor, tidy } from './tensor.ts'
import type { Operand, Shape } from './tensor.ts'

/**
 * Map a possibly negative dimension index to `[0, rank)`. Negative indices count from the end.
 *
 * @param dim - Index of a dimension.
 * @param rank - Number of dimensions.
 * @throws If `dim` is outside of `[-rank, rank)`.
 */
export function normalizeDim(dim: number, rank: number): number {
  const d = dim < 0 ? dim + rank : dim
  if (d < 0 || d >= rank) throw new Error(`Dimension ${dim} is out of range for ${rank} dimensions`)
  return d
}

/**
 * Normalize one or more dimension indices with `normalizeDim`.
 *
 * @param dims - One or more dimensions, by default all.
 * @param rank - Number of dimensions.
 * @throws If a dimension is out of range or repeated.
 */
export function normalizeDims(dims: number | readonly number[] | undefined, rank: number): number[] {
  const normalized = dims === undefined ? Array.from({ length: rank }, (_, d) => d) : [dims].flat().map((d) => normalizeDim(d, rank))
  if (new Set(normalized).size !== normalized.length) throw new Error(`Dimensions must be unique, got [${normalized}]`)
  return normalized
}

/**
 * Write `source`, broadcast, into the elements of the view `target`.
 *
 * This is the only operation that changes values in place. It is used to build new tensors and never applied to tensors
 * that were handed out. The values are converted to the dtype of the target. Nothing is recorded for differentiation.
 *
 * @param target - View whose elements are overwritten.
 * @param source - Tensor or scalar that broadcasts to the shape of `target`.
 */
export function assign(target: Tensor, source: Operand): void {
  let src = source
  if (src instanceof Tensor && src.storage === target.storage) src = copy(src)
  const from = src instanceof Tensor ? src.dtype : 'complex64'
  const wgsl = (): string => {
    const slot = META_INPUTS
    let value = wgslCast(`vec2<f32>(bitcast<f32>(M[${slot}]), bitcast<f32>(M[${slot + 1}]))`, 'complex64', target.dtype)
    if (target.dtype === 'int32') value = `M[${slot + 2}]`
    if (src instanceof Tensor) value = wgslCast('A[p0]', from, target.dtype)
    return `${kernelHead(`${src instanceof Tensor ? `@group(0) @binding(1) var<storage, read> A: array<${wgslType(from)}>;` : ''}
@group(0) @binding(${src instanceof Tensor ? 2 : 1}) var<storage, read_write> O: array<${wgslType(target.dtype)}>;`)}
  ${stridedPositions(2, META_INPUTS)}
  O[p1] = ${value};
}`
  }
  const bindings = [{ buffer: target.storage.buffer, write: true }]
  if (src instanceof Tensor) bindings.unshift({ buffer: src.storage.buffer, write: false })
  run(
    `assign:${src instanceof Tensor ? from : 'scalar'}:${target.dtype}`,
    wgsl,
    stridedMeta(target.shape, [src instanceof Tensor ? src : toComplex(src), target]),
    bindings,
    target.size,
  )
}

/**
 * New contiguous tensor filled with `value`. Unlike the result of `full` it has a stored element of its own for every
 * position.
 *
 * @param shape - Shape of the tensor.
 * @param value - Value of all elements.
 * @param dtype - Element type.
 */
export function filled(shape: Shape, value: Scalar, dtype: DType): Tensor {
  const out = Tensor.empty(shape, dtype)
  assign(out, value)
  return out
}

/** Stored values that the tensors of `full` share. */
const singles = perDevice(() => new Map<string, Tensor>())
/** Largest number of stored values that are kept for `full`. */
const MAX_SINGLES = 256

/**
 * Tensor of `shape` with all elements equal to `value`, as `torch.full`.
 *
 * All elements share one stored value: the tensor is a broadcast view with strides of zero and takes no memory per
 * element.
 *
 * @param shape - Shape of the tensor.
 * @param value - Value of all elements.
 * @param dtype - Element type, by default that of `tensor(value)`: `float32` for a number.
 */
export function full(shape: Shape, value: Scalar, dtype?: DType): Tensor {
  const { re, im } = toComplex(value)
  const key = `${dtype ?? typeof value}:${re}:${im}`
  const stored = singles()
  let single = stored.get(key)
  if (!single) {
    single = tensor(value, { shape: [], dtype })
    if (stored.size < MAX_SINGLES) stored.set(key, keep(single))
  }
  const out = single.view(shape, shape.map(() => 0), 0)
  if (stored.get(key) !== single) single.dispose()
  return out
}

/**
 * Tensor of zeros, as a broadcast view of one stored value. See `full`.
 *
 * @param shape - Shape of the tensor.
 * @param dtype - Element type.
 */
export const zeros = (shape: Shape, dtype: DType = 'float32'): Tensor => full(shape, 0, dtype)
/**
 * Tensor of ones, as a broadcast view of one stored value. See `full`.
 *
 * @param shape - Shape of the tensor.
 * @param dtype - Element type.
 */
export const ones = (shape: Shape, dtype: DType = 'float32'): Tensor => full(shape, 1, dtype)
/** Zeros with the shape and dtype of `x`. See `full`. */
export const zerosLike = (x: Tensor): Tensor => zeros(x.shape, x.dtype)
/** Ones with the shape and dtype of `x`. See `full`. */
export const onesLike = (x: Tensor): Tensor => ones(x.shape, x.dtype)

/**
 * Values `start, start + step, ...` below `stop`, as `torch.arange`. `arange(n)` counts from zero to `n - 1`.
 *
 * The values are computed in `float32`, also for integer arguments, for which PyTorch returns integers: pass
 * `dtype: 'int32'` for those. Integers are exact up to `2^24`.
 *
 * @param start - First value, or the end if `stop` is omitted.
 * @param stop - End, which is not included.
 * @param step - Difference between neighbours.
 * @param dtype - Element type of the result.
 * @returns A one-dimensional tensor with `ceil((stop - start) / step)` elements.
 */
export function arange(start: number, stop?: number, step = 1, dtype: DType = 'float32'): Tensor {
  if (stop === undefined) return arange(0, start, step, dtype)
  const n = Math.max(0, Math.ceil((stop - start) / step))
  const values = dtype === 'int32' ? new Int32Array(n) : new Float32Array(n)
  for (let i = 0; i < n; i++) values[i] = start + i * step
  return tensor(values, { dtype })
}

/**
 * `steps` evenly spaced values from `start` to `stop`, both included, as a one-dimensional `float32` tensor.
 *
 * @param start - First value.
 * @param stop - Last value.
 * @param steps - Number of values. A single value is `start`.
 */
export function linspace(start: number, stop: number, steps: number): Tensor {
  return tensor(Float32Array.from({ length: steps }, (_, i) => (steps === 1 ? start : start + (i * (stop - start)) / (steps - 1))))
}

/**
 * Identity matrix of shape `(n, n)`.
 *
 * @param n - Number of rows and columns.
 * @param dtype - Element type.
 */
export function eye(n: number, dtype: DType = 'float32'): Tensor {
  const data = new Float32Array(n * n)
  for (let i = 0; i < n; i++) data[i * n + i] = 1
  return cast(tensor(data, { shape: [n, n] }), dtype)
}

/** Strides that view `x` in the shape `target`, if that is possible without a copy. */
function viewStrides(x: Tensor, target: Shape): number[] | undefined {
  if (x.isContiguous || x.size === 0) return contiguousStrides(target)
  const old = x.shape.flatMap((n, d) => (n === 1 ? [] : [[n, x.strides[d]]]))
  const strides = target.map(() => 0)
  let dim = target.length - 1
  while (old.length) {
    // join neighbouring dimensions that continue each other in memory
    let [count, stride] = old.pop()!
    while (old.length && old.at(-1)![1] === count * stride) count *= old.pop()![0]
    // and split them into dimensions of the target
    for (; count > 1; dim--) {
      if (count % target[dim]) return undefined
      if (target[dim] === 1) continue
      strides[dim] = stride
      stride *= target[dim]
      count /= target[dim]
    }
  }
  return strides
}

/**
 * For each dimension of the old shape, whether it can be collapsed to a singleton before reshaping.
 *
 * Dimensions of both shapes are grouped from the right into the smallest groups with the same number of
 * elements. A group whose old dimensions all have stride zero stays broadcast.
 */
function collapsible(oldShape: Shape, newShape: Shape, oldStrides: readonly number[]): boolean[] {
  const collapse: boolean[] = []
  let [pointerOld, pointerNew] = [oldShape.length - 1, newShape.length - 1]
  while (pointerOld >= 0) {
    let [productNew, productOld] = [1, 1]
    const group: number[] = []
    while (productOld !== productNew || !group.length) {
      if (productOld <= productNew) {
        productOld *= oldShape[pointerOld]
        group.push(pointerOld--)
      } else productNew *= newShape[pointerNew--]
    }
    const broadcasted = group.every((d) => oldShape[d] === 1 || oldStrides[d] === 0)
    collapse.push(...group.map(() => broadcasted))
  }
  return collapse.reverse()
}

/**
 * Same elements, in C order, in a new shape, as `torch.reshape`.
 *
 * A view if possible. Otherwise the elements are copied, but broadcast dimensions stay broadcast unless they are joined
 * with others. Differentiable.
 *
 * @param x - Tensor to reshape.
 * @param shape - New shape. One entry may be -1 and is inferred from the number of elements.
 * @throws If the number of elements does not fit `shape`.
 */
export function reshape(x: Tensor, shape: Shape): Tensor {
  const known = shape.reduce((a, b) => (b === -1 ? a : a * b), 1)
  const target = shape.map((n) => (n === -1 ? x.size / known : n))
  if (sizeOf(target) !== x.size || target.some((n) => !Number.isInteger(n) || n < 0)) {
    throw new Error(`Cannot reshape [${x.shape}] to [${shape}]`)
  }
  let source = x
  let strides = viewStrides(x, target)
  if (!strides) {
    const collapse = collapsible(x.shape, target, x.strides)
    source = expand(contiguous(index(x, ...collapse.map((c): Index => (c ? [0, 1] : null)))), x.shape)
    strides = viewStrides(source, target)!
  }
  const out = source.view(target, strides, source.offset)
  // the host copy is in the order of the memory, which a copy changes
  if (source === x) out.host = x.host
  return record(out, [x], (g) => [reshape(g, x.shape)], [])
}

/**
 * Join the dimensions `start` to `end`, both included, into one, as `torch.flatten`. By default all dimensions. A
 * scalar becomes a tensor of shape `(1)`.
 *
 * @param x - Tensor to flatten.
 * @param start - First dimension to join.
 * @param end - Last dimension to join.
 */
export const flatten = (x: Tensor, start = 0, end = -1): Tensor => {
  if (x.rank === 0) return reshape(x, [1])
  const a = normalizeDim(start, x.rank)
  const b = normalizeDim(end, x.rank)
  return reshape(x, [...x.shape.slice(0, a), -1, ...x.shape.slice(b + 1)])
}

/**
 * Split dimension `dim` into dimensions of `sizes`, as `torch.unflatten`.
 *
 * @param x - Tensor to reshape.
 * @param dim - Dimension to split.
 * @param sizes - Sizes that replace it. One entry may be -1.
 */
export const unflatten = (x: Tensor, dim: number, sizes: Shape): Tensor => {
  const d = normalizeDim(dim, x.rank)
  return reshape(x, [...x.shape.slice(0, d), ...sizes, ...x.shape.slice(d + 1)])
}

/**
 * Reorder the dimensions, as a view: dimension `k` of the result is dimension `dims[k]` of `x`.
 *
 * @param x - Tensor to permute.
 * @param dims - A permutation of all dimensions of `x`.
 * @throws If `dims` is not a permutation.
 */
export function permute(x: Tensor, dims: readonly number[]): Tensor {
  const order = dims.map((d) => normalizeDim(d, x.rank))
  if (new Set(order).size !== x.rank) throw new Error(`[${dims}] is not a permutation of ${x.rank} dimensions`)
  const out = x.view(
    order.map((d) => x.shape[d]),
    order.map((d) => x.strides[d]),
    x.offset,
  )
  const inverse = order.map((_, d) => order.indexOf(d))
  return record(out, [x], (g) => [permute(g, inverse)], [])
}

/**
 * Move dimensions of `x` to new positions, as a view. The other dimensions keep their order. As `torch.moveaxis`.
 *
 * @param x - Tensor to permute.
 * @param source - Dimensions to move.
 * @param destination - Position of each of them in the result.
 */
export function moveaxis(x: Tensor, source: number | number[], destination: number | number[]): Tensor {
  const from = normalizeDims(source, x.rank)
  const to = normalizeDims(destination, x.rank)
  const rest = x.shape.map((_, d) => d).filter((d) => !from.includes(d))
  const order = new Array<number>(x.rank)
  to.forEach((d, k) => (order[d] = from[k]))
  for (let d = 0; d < x.rank; d++) if (order[d] === undefined) order[d] = rest.shift()!
  return permute(x, order)
}

/**
 * Swap the dimensions `dim0` and `dim1`, as a view. By default the last two, i.e. the matrix transpose without
 * conjugation.
 */
export const transpose = (x: Tensor, dim0 = -2, dim1 = -1): Tensor => {
  const order = x.shape.map((_, d) => d)
  const a = normalizeDim(dim0, x.rank)
  const b = normalizeDim(dim1, x.rank)
  order[a] = b
  order[b] = a
  return permute(x, order)
}

/** Conjugate transpose of the last two dimensions, as `torch.adjoint`. A view for real tensors. */
export const adjoint = (x: Tensor): Tensor => transpose(x.conj())

/**
 * Broadcast to `shape` without copying, as `torch.expand`: dimensions of size one are repeated and new leading
 * dimensions are added, with strides of zero.
 *
 * @param x - Tensor to broadcast.
 * @param shape - Target shape. Every size has to be given; -1 is not supported.
 * @returns A view, or `x` itself if it has the shape already.
 * @throws If `x` does not broadcast to `shape`.
 */
export function expand(x: Tensor, shape: Shape): Tensor {
  const target = broadcastShapes(x.shape, shape)
  if (target.length !== shape.length || target.some((n, d) => n !== shape[d])) {
    throw new Error(`Cannot expand [${x.shape}] to [${shape}]`)
  }
  if (x.rank === shape.length && x.shape.every((n, d) => n === shape[d])) return x
  return record(x.view(shape, broadcastStrides(x, shape), x.offset), [x], (g) => [g], [])
}

/**
 * Broadcast all tensors to their common shape without copying, as `torch.broadcast_tensors`.
 *
 * @throws If the shapes do not broadcast.
 */
export function broadcastTensors(...tensors: Tensor[]): Tensor[] {
  const shape = broadcastShapes(...tensors.map((x) => x.shape))
  return tensors.map((x) => expand(x, shape))
}

/**
 * Insert `n` dimensions of size one, as a view. `(1, 2, 3)` with `dim = 2` and `n = 2` becomes `(1, 2, 1, 1, 3)`.
 *
 * @param x - Tensor to unsqueeze.
 * @param dim - Position of the first new dimension in the result if `n` is one. `-1` appends the dimensions, 0 puts
 *   them in front.
 * @param n - Number of dimensions. Nothing is inserted if it is not positive.
 */
export function unsqueeze(x: Tensor, dim: number, n = 1): Tensor {
  if (n <= 0) return x
  const d = normalizeDim(dim, x.rank + 1)
  const inserted = new Array<number>(n).fill(1)
  return reshape(x, x.shape.toSpliced(d, 0, ...inserted))
}

/**
 * Append dimensions of size one until all tensors have the same number of dimensions, as views.
 *
 * @param tensors - Tensors to unsqueeze.
 * @param ndim - Smallest number of dimensions of the results.
 */
export function unsqueezeTensorsRight(tensors: Tensor[], ndim = 0): Tensor[] {
  const rank = Math.max(ndim, ...tensors.map((x) => x.rank))
  return tensors.map((x) => unsqueeze(x, -1, rank - x.rank))
}

/**
 * Reduce expanded dimensions in a view to singletons.
 *
 * Reduce either all or specific dimensions to a singleton if they point to the same memory address, i.e. have a stride
 * of zero. This undoes `expand`.
 *
 * @param x - Input tensor.
 * @param dims - Dimensions that are considered, by default all.
 * @returns A view of `x` with the same number of dimensions.
 */
export function reduceView(x: Tensor, dims?: number | readonly number[]): Tensor {
  const reduced = normalizeDims(dims, x.rank)
  return index(x, ...x.shape.map((_, d): Index => (x.strides[d] === 0 && reduced.includes(d) ? [0, 1] : null)))
}

/**
 * Replace dimensions along which all values are equal by singletons.
 *
 * Values count as equal if they differ by at most `tol`, for complex tensors in real and imaginary part; integers and
 * booleans are compared exactly. The values have to be read back to decide, so unlike the Python function this is
 * asynchronous. Returns a copy if dimensions were reduced, as a view would keep the memory of `x` alive, and a view if
 * nothing was reduced or broadcasted dimensions remain.
 *
 * @param x - Input tensor.
 * @param tol - Tolerance.
 * @param dims - Dimensions to try to reduce to singletons. By default all.
 * @returns A tensor that broadcasts to `x`, with the same number of dimensions.
 */
export async function reduceRepeat(x: Tensor, tol = 1e-6, dims?: readonly number[]): Promise<Tensor> {
  const candidates = normalizeDims(dims, x.rank)
  const singleton = x.shape.map((n, d) => candidates.includes(d) && (n === 1 || x.strides[d] === 0))
  const undecided = candidates.filter((d) => !singleton[d])
  if (undecided.length && x.size) {
    const repeats = tidy(() => {
      // the comparison does not need gradients
      let values = x.detach()
      if (x.dtype === 'complex64') values = values.viewAsReal()
      if (x.dtype === 'bool') values = values.cast('int32')
      // if the distance between maximum and minimum is at most the tolerance, all values are the same
      const close = (high: Tensor, low: Tensor): Tensor => (isFloating(values.dtype) ? high.sub(low).le(tol) : high.eq(low))
      return stack(undecided.map((d) => close(values.max(d), values.min(d)).all()))
    })
    const constant = await repeats.data()
    repeats.dispose()
    undecided.forEach((d, k) => (singleton[d] = constant[k] !== 0))
  }
  return tidy(() => {
    const reduced = x.index(...singleton.map((s): Index => (s ? [0, 1] : null)))
    const broadcasted = reduced.shape.some((n, d) => n > 1 && reduced.strides[d] === 0)
    if (broadcasted || reduced.size === x.size) return reduced
    return reduced.copy()
  })
}

/**
 * Remove dimensions of size one, as a view.
 *
 * @param x - Tensor to squeeze.
 * @param dim - Dimensions to remove if they have size one; others are left. By default all dimensions.
 */
export function squeeze(x: Tensor, dim?: number | number[]): Tensor {
  const dims = normalizeDims(dim, x.rank)
  const keep = x.shape.map((n, d) => !(dims.includes(d) && n === 1))
  const out = x.view(
    x.shape.filter((_, d) => keep[d]),
    x.strides.filter((_, d) => keep[d]),
    x.offset,
  )
  return record(out, [x], (g) => [reshape(g, x.shape)], [])
}

/** Reverse the order of elements along `dims`. Unlike `torch.flip` this is a view, with negative strides. */
export function flip(x: Tensor, dims: number | number[]): Tensor {
  const flipped = normalizeDims(dims, x.rank)
  let offset = x.offset
  const strides = x.strides.map((s, d) => {
    if (!flipped.includes(d)) return s
    offset += (x.shape[d] - 1) * s
    return -s
  })
  return record(x.view(x.shape, strides, offset), [x], (g) => [flip(g, flipped)], [])
}

/**
 * `[start, stop, step]` with Python semantics: the elements `start, start + step, ...` before `stop`. Missing or `null`
 * entries take their defaults, negative positions count from the end, positions beyond the ends are clipped and the
 * step may be negative.
 */
export type Slice = readonly [start?: number | null, stop?: number | null, step?: number | null]
/** A boolean mask on the host, see `hostMask`. */
export interface Mask {
  /** The values in C order. Non-zero values select. */
  mask: ArrayLike<number | boolean>
  /** Shape of the mask. It covers as many dimensions of the indexed tensor as it has entries. */
  shape: Shape
}

/** Integer positions along a dimension on the host. Negative positions count from the end. */
export interface Positions {
  /** The positions in C order. */
  values: Int32Array
  /** Shape of the positions. */
  shape: Shape
}

/**
 * Index of one dimension:
 * - an element, which removes the dimension,
 * - a slice, or everything (`null`),
 * - a new dimension of size one (`'new'`), or an ellipsis (`'...'`) for all dimensions that are not indexed,
 * - integer positions: an `Int32Array`, `Positions` or an `int32` tensor created from host data,
 * - a boolean mask over one or more dimensions. Its dimensions of size one select everything.
 */
export type Index = number | Slice | null | 'new' | '...' | Int32Array | Positions | Tensor | Mask

/** Entry of an index after `expandIndex`. */
export type ExpandedIndex = number | Slice | null | 'new' | Positions

/** Positions to select along dimension `dim` of a view. */
interface Pick extends Positions {
  dim: number
}

/** Whether an index is a boolean mask. */
const isMask = (spec: Index): spec is Mask => typeof spec === 'object' && spec !== null && 'mask' in spec
/** Whether an index consists of positions with a shape. */
export const isPositions = (spec: unknown): spec is Positions => typeof spec === 'object' && spec !== null && 'values' in spec && 'shape' in spec && !(spec instanceof Tensor)

/**
 * Read a boolean tensor back so that it can be used as a mask in an index. The number of selected elements depends on
 * the values, which therefore have to be known on the host.
 *
 * @param mask - Boolean tensor, or any tensor whose non-zero elements select.
 */
export async function hostMask(mask: Tensor): Promise<Mask> {
  return { mask: await mask.cast('int32').data(), shape: mask.shape }
}

/** Positions of the non-zero elements of a mask, one entry per dimension, `null` for dimensions of size one. */
function nonzero({ mask, shape }: Mask): (Positions | null)[] {
  const hits = Array.from({ length: sizeOf(shape) }, (_, i) => i).filter((i) => Boolean(mask[i]))
  const strides = contiguousStrides(shape)
  return shape.map((n, d) => (n === 1 ? null : { values: Int32Array.from(hits, (i) => Math.floor(i / strides[d]) % n), shape: [hits.length] }))
}

/**
 * Write an index with one entry for each dimension of `shape`, besides those for new dimensions: the ellipsis is
 * replaced, masks become positions, and negative elements and positions count from the start.
 *
 * @throws If there are more indices than dimensions, more than one ellipsis, an element or position out of range, a mask
 *   of the wrong shape or a tensor of positions that was not created from host data.
 */
export function expandIndex(specs: readonly Index[], shape: Shape): ExpandedIndex[] {
  const consumed = specs.reduce((count: number, s) => count + (s === 'new' || s === '...' ? 0 : isMask(s) ? s.shape.length : 1), 0)
  if (consumed > shape.length) throw new Error(`Too many indices for shape [${shape}]`)
  const dots = specs.indexOf('...')
  if (dots !== specs.lastIndexOf('...')) throw new Error('Only one ellipsis is allowed')
  const full = new Array<Index>(shape.length - consumed).fill(null)
  const all = dots < 0 ? [...specs, ...full] : specs.toSpliced(dots, 1, ...full)
  let d = 0
  const wrap = (i: number): number => {
    if (i < -shape[d] || i >= shape[d]) throw new Error(`Index ${i} is out of range for size ${shape[d]} of dimension ${d}`)
    return i < 0 ? i + shape[d] : i
  }
  return all.flatMap((spec): ExpandedIndex[] => {
    if (spec === 'new') return [spec]
    if (isMask(spec)) {
      if (spec.shape.some((n, k) => n !== 1 && n !== shape[d + k])) throw new Error(`Mask of shape [${spec.shape}] does not fit [${shape}] at dimension ${d}`)
      d += spec.shape.length
      return nonzero(spec)
    }
    let expanded = spec as ExpandedIndex
    if (typeof spec === 'number') expanded = wrap(spec)
    else if (isPositions(spec)) expanded = { values: spec.values.map(wrap), shape: spec.shape }
    else if (spec instanceof Int32Array) expanded = { values: spec.map(wrap), shape: [spec.length] }
    else if (spec instanceof Tensor) {
      if (!spec.host) throw new Error('Index tensors have to be int32 and created from host data. Convert boolean masks with hostMask.')
      expanded = { values: spec.host.map(wrap), shape: spec.shape }
    }
    d++
    return [expanded]
  })
}

/** A view of `x`, and for each dimension of `x` the first element, the step, the count and the dimension of the view or -1. */
function resolve(specs: readonly Index[], x: Tensor): { shape: number[]; strides: number[]; offset: number; ranges: number[][]; picks: Pick[] } {
  const picks: Pick[] = []
  const shape: number[] = []
  const strides: number[] = []
  const ranges: number[][] = []
  let offset = x.offset
  let d = 0
  for (const entry of expandIndex(specs, x.shape)) {
    const spec = isPositions(entry) ? null : entry
    if (isPositions(entry)) picks.push({ ...entry, dim: shape.length })
    if (spec === 'new') {
      shape.push(1)
      strides.push(0)
      continue
    }
    const n = x.shape[d]
    const stride = x.strides[d++]
    if (typeof spec === 'number') {
      offset += spec * stride
      ranges.push([spec, 1, 1, -1])
      continue
    }
    const step = spec?.[2] ?? 1
    if (step === 0) throw new Error('Slice step cannot be zero')
    const bound = (v: number | null | undefined, fallback: number): number => {
      if (v === null || v === undefined) return fallback
      const i = v < 0 ? v + n : v
      return step > 0 ? Math.min(Math.max(i, 0), n) : Math.min(Math.max(i, -1), n - 1)
    }
    const start = bound(spec?.[0], step > 0 ? 0 : n - 1)
    const stop = bound(spec?.[1], step > 0 ? n : -1)
    ranges.push([start, step, Math.max(0, Math.ceil((stop - start) / step)), shape.length])
    shape.push(ranges.at(-1)![2])
    strides.push(stride * step)
    offset += start * stride
  }
  return { shape, strides, offset, ranges, picks }
}

/**
 * Indexing as in PyTorch: `index(x, '...', 0, [1, 5])` is `x[..., 0, 1:5]` in Python. Differentiable.
 *
 * Elements and slices give a view. Positions select elements, as a copy: those of one dimension replace it by the
 * dimensions of the positions. Positions along several dimensions are paired and broadcast against single positions.
 * The dimensions of the pairs are at the place of the indexed dimensions if these are neighbours, and in front
 * otherwise.
 *
 * @param x - Tensor to index.
 * @param specs - One index per dimension, in order. See `Index`. Dimensions without one are taken whole.
 * @throws If the index does not fit the shape, see `expandIndex`, if a step is zero, or if the numbers of paired
 *   positions differ.
 */
export function index(x: Tensor, ...specs: Index[]): Tensor {
  const { shape, strides, offset, picks } = resolve(specs, x)
  const view = record(x.view(shape, strides, offset), [x], (g) => [embed(g, x.shape, ...specs)], [])
  if (!picks.length) return view
  if (picks.length === 1) return indexSelect(view, picks[0].dim, tensor(picks[0].values, { shape: picks[0].shape }))
  const paired = picks.find((pick) => pick.values.length !== 1) ?? picks[0]
  if (picks.some(({ values }) => values.length !== 1 && values.length !== paired.values.length)) {
    throw new Error(`Positions of shapes ${picks.map((pick) => `[${pick.shape}]`).join(', ')} cannot be paired`)
  }
  const dims = picks.map((pick) => pick.dim)
  const joined = flatten(moveaxis(view, dims, dims.map((_, k) => k)), 0, dims.length - 1)
  const flat = paired.values.map((_, i) => picks.reduce((position, { values, dim }) => position * shape[dim] + values[values.length === 1 ? 0 : i], 0))
  const picked = indexSelect(joined, 0, tensor(flat, { shape: paired.shape }))
  const front = paired.shape.map((_, k) => k)
  return dims.every((d, k) => d === dims[0] + k) ? moveaxis(picked, front, front.map((k) => k + dims[0])) : picked
}

/**
 * Zeros of `shape` with `value` written to the elements selected by `specs`. Adjoint of `index` for elements and slices.
 * Dimensions indexed by positions or masks are taken whole.
 *
 * @param value - Values, which broadcast to the shape of the selection.
 * @param shape - Shape of the result.
 * @param specs - Selection, as for `index`.
 * @returns A new tensor with the dtype of `value`.
 */
export function embed(value: Tensor, shape: Shape, ...specs: Index[]): Tensor {
  const out = Tensor.empty(shape, value.dtype)
  const selected = resolve(specs, out)
  const strides = broadcastStrides(value, selected.shape)
  const meta = stridedMeta(shape, [], 1 + 4 * MAX_RANK)
  meta[META_INPUTS] = value.offset
  selected.ranges.forEach(([start, step, count, d], k) => meta.set([start, step, count, strides[d] ?? 0], META_INPUTS + 1 + 4 * k))
  const wgsl = (): string => `${kernelHead(`@group(0) @binding(1) var<storage, read> A: array<${wgslType(value.dtype)}>;
@group(0) @binding(2) var<storage, read_write> O: array<${wgslType(value.dtype)}>;`)}
  var rem = i;
  var p = M[${META_INPUTS}];
  var inside = true;
  for (var d = M[2] - 1; d >= 0; d--) {
    let range = ${META_INPUTS + 1} + 4 * d;
    let c = rem % M[4 + d] - M[range];
    rem = rem / M[4 + d];
    let k = c / M[range + 1];
    inside = inside && k * M[range + 1] == c && k >= 0 && k < M[range + 2];
    p += k * M[range + 3];
  }
  if (inside) { O[i] = A[p]; } else { O[i] = ${wgslType(value.dtype)}(); }
}`
  run(`embed:${value.dtype}`, wgsl, meta, [{ buffer: value.storage.buffer }, { buffer: out.storage.buffer, write: true }], out.size)
  return record(out, [value], (g) => [index(g, ...specs)], [])
}

/** The range `[start, start + length)` along `dim`, as a view. As `torch.narrow`. */
export function narrow(x: Tensor, dim: number, start: number, length: number): Tensor {
  const d = normalizeDim(dim, x.rank)
  return index(x, ...new Array<Index>(d).fill(null), [start, start + length])
}

/** Element `i` along `dim`, as a view without that dimension. As `torch.select`. Negative `i` count from the end. */
export function select(x: Tensor, dim: number, i: number): Tensor {
  return index(x, ...new Array<Index>(normalizeDim(dim, x.rank)).fill(null), i)
}

/** The slices along `dim` as a list of views without that dimension, as `torch.unbind`. */
export const unbind = (x: Tensor, dim = 0): Tensor[] =>
  Array.from({ length: x.shape[normalizeDim(dim, x.rank)] }, (_, i) => select(x, dim, i))

/**
 * Join tensors along the existing dimension `dim`, as `torch.cat`. Dimensions that are broadcast in all tensors stay
 * broadcast.
 *
 * @param tensors - Tensors with the same shape in all dimensions but `dim`. Their dtypes are promoted.
 * @param dim - Dimension to join along.
 * @returns A new tensor, or the tensor itself if there is only one.
 */
export function cat(tensors: Tensor[], dim = 0): Tensor {
  if (tensors.length === 1) return tensors[0]
  const d = normalizeDim(dim, tensors[0].rank)
  const shared = tensors[0].shape.map((n, k) => n > 1 && k !== d && tensors.every((x) => x.strides[k] === 0))
  if (shared.includes(true)) {
    const joined = cat(
      tensors.map((x) => index(x, ...shared.map((s): Index => (s ? [0, 1] : null)))),
      d,
    )
    return expand(joined, tensors[0].shape.with(d, joined.shape[d]))
  }
  const sizes = tensors.map((x) => x.shape[d])
  let end = 0
  const starts = sizes.map((size) => (end += size) - size)
  const out = Tensor.empty(tensors[0].shape.with(d, end), promote(...tensors.map((x) => x.dtype)))
  tensors.forEach((x, k) => {
    const part = narrow(out, d, starts[k], sizes[k])
    assign(part, x)
    part.dispose()
  })
  return record(
    out,
    tensors,
    (g) => tensors.map((_, k) => () => narrow(g, d, starts[k], sizes[k])),
    [],
  )
}

/** Join tensors of the same shape along a new dimension at position `dim`, as `torch.stack`. */
export const stack = (tensors: Tensor[], dim = 0): Tensor =>
  cat(
    tensors.map((x) => unsqueeze(x, dim)),
    dim,
  )

/**
 * Pad the last dimensions with zeros, or crop them for negative widths.
 *
 * `widths` holds `[before, after]` for the last `widths.length` dimensions in order of the dimensions;
 * `torch.nn.functional.pad` lists them from the last dimension backwards. `padNd` pads other dimensions and with other
 * values.
 *
 * @param x - Tensor to pad.
 * @param widths - Elements to add before and after each of the last dimensions.
 * @returns A view if nothing is added, a new tensor otherwise.
 */
export function pad(x: Tensor, widths: readonly (readonly [number, number])[]): Tensor {
  const lead = new Array<Index>(x.rank - widths.length).fill(null)
  const cropped = index(x, ...lead, ...widths.map(([before, after]): Slice => [Math.max(0, -before), after < 0 ? after : null]))
  if (widths.every(([before, after]) => before <= 0 && after <= 0)) return cropped
  const shape = cropped.shape.map((n, d) => {
    const w = widths[d - lead.length]
    return w ? n + Math.max(0, w[0]) + Math.max(0, w[1]) : n
  })
  const inner = widths.map(([before], k): Slice => [Math.max(0, before), Math.max(0, before) + cropped.shape[lead.length + k]])
  return embed(cropped, shape, ...lead, ...inner)
}

/**
 * Shift elements cyclically by `shifts` along `dims`, as `torch.roll`: element `i` moves to `(i + shift) mod n`.
 *
 * @param x - Tensor to shift.
 * @param shifts - One shift per entry of `dims`.
 * @param dims - Dimensions to shift along.
 */
export function roll(x: Tensor, shifts: number | number[], dims: number | number[]): Tensor {
  const allDims = [dims].flat()
  return [shifts].flat().reduce((y, shift, k) => {
    const d = normalizeDim(allDims[k], x.rank)
    const n = y.shape[d]
    const s = ((shift % n) + n) % n
    if (s === 0) return y
    return cat([narrow(y, d, n - s, s), narrow(y, d, 0, n - s)], d)
  }, x)
}

/**
 * Move the zero frequency from the first element to the centre `n // 2` of the dimensions `dims`, as
 * `torch.fft.fftshift`. Unlike there, `dims` has to be given.
 */
export const fftshift = (x: Tensor, dims: number[]): Tensor =>
  roll(
    x,
    dims.map((d) => x.shape[normalizeDim(d, x.rank)] >> 1),
    dims,
  )

/** Inverse of `fftshift`: move the centre `n // 2` of the dimensions `dims` to the first element. */
export const ifftshift = (x: Tensor, dims: number[]): Tensor =>
  roll(
    x,
    dims.map((d) => -(x.shape[normalizeDim(d, x.rank)] >> 1)),
    dims,
  )

/**
 * View a complex tensor as a `float32` tensor with a last dimension of size two holding real and imaginary part, as
 * `torch.view_as_real`.
 *
 * @throws If `x` is not complex.
 */
export function viewAsReal(x: Tensor): Tensor {
  if (x.dtype !== 'complex64') throw new Error('viewAsReal needs a complex tensor')
  const out = x.view([...x.shape, 2], [...x.strides.map((s) => 2 * s), 1], 2 * x.offset, 'float32')
  return record(out, [x], (g) => [viewAsComplex(g)], [])
}

/**
 * View a `float32` tensor with a last dimension of size two, holding real and imaginary part, as a complex tensor
 * without that dimension. As `torch.view_as_complex`, but a tensor whose pairs are not stored side by side is copied
 * first.
 *
 * @throws If `x` is not `float32` or its last dimension is not of size two.
 */
export function viewAsComplex(x: Tensor): Tensor {
  if (x.dtype !== 'float32' || x.shape.at(-1) !== 2) throw new Error('viewAsComplex needs a float32 tensor with last dimension 2')
  let dense = x
  if (x.strides.at(-1) !== 1 || x.offset % 2 || x.strides.slice(0, -1).some((s) => s % 2)) dense = copy(x)
  const out = dense.view(x.shape.slice(0, -1), dense.strides.slice(0, -1).map((s) => s / 2), dense.offset / 2, 'complex64')
  return record(out, [x], (g) => [viewAsReal(g)], [])
}

/**
 * Coordinate grids of 1D tensors with matrix indexing, as `torch.meshgrid(..., indexing='ij')`: output `k` has the
 * shape `(n_0, ..., n_last)` and varies along dimension `k` only. The grids are broadcast views.
 */
export function meshgrid(...tensors: Tensor[]): Tensor[] {
  const shape = tensors.map((x) => x.size)
  return tensors.map((x, k) =>
    expand(
      reshape(
        x,
        shape.map((n, d) => (d === k ? n : 1)),
      ),
      shape,
    ),
  )
}
