/** Reductions and tensor contractions. */
import { backend, kernelHead, run } from '../backend/device.ts'
import { isComplex, promote, wgslCast, wgslType } from './dtype.ts'
import type { DType } from './dtype.ts'
import { META_INPUTS, PRELUDE, abs, add, cast, conj, div, eq, mul, mulConj, sqrt, square, stridedMeta, sub, where } from './map.ts'
import { MAX_RANK, Tensor, record, sizeOf } from './tensor.ts'
import type { Shape } from './tensor.ts'
import { expand, normalizeDim, normalizeDims, pad, reshape } from './views.ts'

/** The reductions of the kernel `reduceProduct`. */
type Reduction = 'sum' | 'prod' | 'max' | 'min' | 'argmax' | 'argmin'

/** Names of the inputs in the WGSL of a kernel. */
const NAMES = ['a', 'b', 'c', 'd']
/** Number of elements one GPU thread reduces. Longer reductions take several passes. */
const CHUNK = 128
/**
 * Start of `max` and `min`, which only an empty reduction returns. WGSL has no literals for the infinities and the
 * lowest integer, so the kernel reads them from the meta buffer at `M[start]`.
 */
const LOWEST: Record<string, number> = { float32: -Infinity, int32: -(2 ** 31), bool: 0 }
/** Start of `min`, as `LOWEST` is for `max`. */
const HIGHEST: Record<string, number> = { float32: Infinity, int32: 2 ** 31 - 1, bool: 1 }

/**
 * WGSL of the start value and of the combination of the accumulator `acc` with the element `v`, for `op` on `dtype`.
 */
function reduction(op: Reduction, dtype: DType, start: number): { init: string; combine: string } {
  const one = wgslCast('1.0', 'float32', dtype)
  if (op === 'sum') return { init: `${wgslType(dtype)}()`, combine: 'acc + v' }
  if (op === 'prod') return { init: one, combine: isComplex(dtype) ? 'cmul(acc, v)' : 'acc * v' }
  const starts: Partial<Record<DType, string>> = { float32: `bitcast<f32>(M[${start}])`, int32: `M[${start}]`, bool: `u32(M[${start}])` }
  const init = starts[dtype]
  if (init === undefined) throw new Error(`${op} is not defined for ${dtype}`)
  // `fmax` and `fmin` return a NaN, as PyTorch does
  const name = (dtype === 'float32' ? 'f' : '') + (op === 'max' || op === 'argmax' ? 'max' : 'min')
  // the first element replaces the start, so that infinities and the lowest integer are found
  return { init, combine: `select(${name}(acc, v), v, q == chunk)` }
}

/** Whether the elements of the dimensions of `shape` after the first `outerRank` are evenly spaced in the memory of input `k` of `meta`. */
function evenlySpaced(meta: Int32Array, k: number, shape: Shape, outerRank: number): boolean {
  const strides = shape.map((_, d) => meta[META_INPUTS + (MAX_RANK + 1) * k + 1 + d])
  return strides.every((stride, d) => d < outerRank || shape[d] === 1 || stride === strides.at(-1)! * sizeOf(shape.slice(d + 1)))
}

/**
 * Edge of the tile of outputs that one workgroup of `matrixProduct` computes, and number of summed elements it loads
 * at a time. A quarter of a tile is the number of threads of a workgroup, which has to be the one `run` dispatches.
 */
const TILE = 32

/**
 * The sum of the product of two `inputs` as a matrix product `out[..., i, k] = sum_j x[..., i, j] y[..., j, k]`,
 * if it is one: `x` does not change along the last kept dimension `k`, `y` not along `i` before it, and the summed
 * elements `j` of both are evenly spaced. Returns undefined otherwise.
 *
 * A workgroup computes a tile of `TILE x TILE` outputs. Its threads copy the rows of `x` and the columns of `y` of the
 * tile to memory of the workgroup, `TILE` values of `j` at a time, so that each element is read from the tensors
 * once per tile. A thread sums four neighbouring `k` of a row.
 */
function matrixProduct(inputs: Tensor[], shape: Shape, outerRank: number, dtype: DType): Tensor | undefined {
  const [i, k] = [outerRank - 2, outerRank - 1]
  const row = inputs.findIndex((x, at) => x.strides[k] === 0 && inputs[1 - at]?.strides[i] === 0)
  if (inputs.length !== 2 || row < 0 || backend() !== 'gpu' || !(dtype === 'float32' || dtype === 'complex64')) return undefined
  // small matrices leave most threads of a tile idle
  if (Math.min(shape[i], TILE) * Math.min(shape[k], TILE) < (TILE * TILE) / 4) return undefined
  const [x, y] = [inputs[row], inputs[1 - row]]
  const slot = MAX_RANK + 1
  const [X, Y, extra] = [META_INPUTS, META_INPUTS + slot, META_INPUTS + 2 * slot]
  const meta = stridedMeta(shape, [x, y], 2)
  if (!evenlySpaced(meta, 0, shape, outerRank) || !evenlySpaced(meta, 1, shape, outerRank)) return undefined
  const parts = isComplex(dtype) ? ['x', 'y'] : ['']
  const each = (f: (part: string) => string): string => parts.map(f).join('\n    ')
  const four = (f: (t: number) => string): string => `vec4<f32>(${[0, 1, 2, 3].map(f).join(', ')})`
  const load = (name: string, t: Tensor, position: string, part: string): string =>
    wgslCast(`${name}[${position}]`, t.dtype, dtype) + (part && `.${part}`)
  const product = (t: number): string => {
    const b = `[b + ${(TILE / 4) * t}]`
    if (!isComplex(dtype)) return `acc += a[${t}] * SB${b};`
    return `accx += ax[${t}] * SBx${b} - ay[${t}] * SBy${b}; accy += ax[${t}] * SBy${b} + ay[${t}] * SBx${b};`
  }
  const wgsl = (): string => `
@group(0) @binding(0) var<storage, read> M: array<i32>;
@group(0) @binding(1) var<storage, read> A: array<${wgslType(x.dtype)}>;
@group(0) @binding(2) var<storage, read> B: array<${wgslType(y.dtype)}>;
@group(0) @binding(3) var<storage, read_write> O: array<${wgslType(dtype)}>;
${each((c) => `var<workgroup> SA${c}: array<vec4<f32>, ${(TILE * TILE) / 4}>;\nvar<workgroup> SB${c}: array<vec4<f32>, ${(TILE * TILE) / 4}>;`)}
@compute @workgroup_size(${TILE / 4}, ${TILE})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let tile = i32(group.x) + i32(group.y) * (M[1] / ${(TILE * TILE) / 4});
  let k = M[${extra}];
  let size = vec3<i32>(M[3 + k], M[4 + k], M[${extra + 1}]);
  let tiles = (size.xy + ${TILE - 1}) / ${TILE};
  let lx = i32(local.x);
  let ly = i32(local.y);
  let row = ${TILE} * ((tile / tiles.y) % tiles.x) + ly;
  let col = ${TILE} * (tile % tiles.y) + 4 * lx;
  var rem = tile / (tiles.x * tiles.y);
  let out = (rem * size.x + row) * size.y + col;
  var pa = M[${X}] + row * M[${X} + k];
  var pb = M[${Y}] + col * M[${Y + 1} + k];
  for (var d = k - 2; d >= 0; d--) {
    let c = rem % M[4 + d];
    rem = rem / M[4 + d];
    pa += c * M[${X + 1} + d];
    pb += c * M[${Y + 1} + d];
  }
  let sa = M[${X} + M[2]];
  let sb = M[${Y} + M[2]];
  let sk = M[${Y + 1} + k];
  let slot = ${TILE / 4} * ly + lx;
  ${each((c) => `var acc${c} = vec4<f32>();`)}
  for (var j = 0; j < size.z; j += ${TILE}) {
    // each thread copies four elements of its row of x and four of one row of y; beyond the last j they are zero
    let ja = pa + (j + 4 * lx) * sa;
    let jb = pb + (j + ly) * sb;
    let inside = vec4<i32>(j + 4 * lx) + vec4<i32>(0, 1, 2, 3) < vec4<i32>(size.z);
    ${each((c) => `SA${c}[slot] = select(vec4<f32>(), ${four((t) => load('A', x, `ja + ${t} * sa`, c))}, inside);
    SB${c}[slot] = select(vec4<f32>(), ${four((t) => load('B', y, `jb + ${t} * sk`, c))}, j + ly < size.z);`)}
    workgroupBarrier();
    for (var q = 0; q < ${TILE / 4}; q++) {
      let b = ${TILE} * q + lx;
      ${each((c) => `let a${c} = SA${c}[${TILE / 4} * ly + q];`)}
      ${[0, 1, 2, 3].map(product).join('\n      ')}
    }
    workgroupBarrier();
  }
  if (row < size.x && tile < M[0] / ${(TILE * TILE) / 4}) {
    for (var t = 0; t < min(4, size.y - col); t++) { O[out + t] = ${isComplex(dtype) ? 'vec2<f32>(accx[t], accy[t])' : 'acc[t]'}; }
  }
}`
  const out = Tensor.empty(shape.slice(0, outerRank), dtype)
  meta.set([k, sizeOf(shape.slice(outerRank))], extra)
  const tiles = sizeOf(shape.slice(0, i)) * Math.ceil(shape[i] / TILE) * Math.ceil(shape[k] / TILE)
  run(`matmul:${dtype}:${x.dtype},${y.dtype}`, wgsl, meta, [{ buffer: x.storage.buffer }, { buffer: y.storage.buffer }, { buffer: out.storage.buffer, write: true }], (tiles * TILE * TILE) / 4)
  return out
}

/**
 * Reduce the product of `inputs` over the trailing dimensions of `shape`.
 *
 * Each input is a view of `shape`, whose first `outerRank` dimensions are kept. Long reductions are split into
 * chunks that are reduced again, which bounds the work per GPU thread and the rounding error of sums. Chunk `j`
 * of `chunks` takes the elements `j, j + chunks, ...`, so that neighbouring threads read neighbouring memory.
 */
function reduceProduct(inputs: Tensor[], shape: Shape, outerRank: number, dtype: DType, op: Reduction): Tensor {
  const tiled = op === 'sum' ? matrixProduct(inputs, shape, outerRank, dtype) : undefined
  if (tiled) return tiled
  const outer = shape.slice(0, outerRank)
  const total = sizeOf(shape.slice(outerRank))
  const isArg = op === 'argmax' || op === 'argmin'
  let chunks = 1
  // the cpu kernel reduces in blocks of its own
  if (total > 2 * CHUNK && !isArg && backend() === 'gpu') chunks = Math.ceil(total / CHUNK)
  const outType: DType = isArg ? 'int32' : dtype
  const out = Tensor.empty([...outer, chunks], outType)
  const slot = MAX_RANK + 1
  const extra = META_INPUTS + slot * inputs.length
  const { init, combine } = reduction(op, dtype, extra + 4)
  // a NaN is larger and smaller than every number, as in PyTorch
  const better = `v ${op === 'argmax' ? '>' : '<'} acc${dtype === 'float32' ? ' || (fnan(v) && !fnan(acc))' : ''}`
  const each = (f: (k: number) => string): string => inputs.map((_, k) => f(k)).join(' ')
  const product = inputs.map((_, k) => NAMES[k]).reduce((x, y) => (isComplex(dtype) ? `cmul(${x}, ${y})` : `${x} * ${y}`))
  const wgsl = (): string => `${PRELUDE}
${kernelHead(`${each((k) => `@group(0) @binding(${k + 1}) var<storage, read> A${k}: array<${wgslType(inputs[k].dtype)}>;`)}
@group(0) @binding(${inputs.length + 1}) var<storage, read_write> O: array<${wgslType(outType)}>;`)}
  let outerRank = M[${extra}];
  let chunk = i % M[${extra + 2}];
  var rem = i / M[${extra + 2}];
  ${each((k) => `var b${k} = M[${META_INPUTS + slot * k}];`)}
  for (var d = outerRank - 1; d >= 0; d--) {
    let c = rem % M[4 + d];
    rem = rem / M[4 + d];
    ${each((k) => `b${k} += c * M[${META_INPUTS + slot * k + 1} + d];`)}
  }
  var acc = ${init};
  var best = 0;
  for (var q = chunk; q < M[${extra + 1}]; q += M[${extra + 2}]) {
    ${each((k) => `var p${k} = b${k};`)}
    if (M[${extra + 3}] == 1) { ${each((k) => `p${k} += q * M[${META_INPUTS + slot * k} + M[2]];`)} } else {
      var r = q;
      for (var d = M[2] - 1; d >= outerRank; d--) {
        let c = r % M[4 + d];
        r = r / M[4 + d];
        ${each((k) => `p${k} += c * M[${META_INPUTS + slot * k + 1} + d];`)}
      }
    }
    ${each((k) => `let ${NAMES[k]} = ${wgslCast(`A${k}[p${k}]`, inputs[k].dtype, dtype)};`)}
    let v = ${product};
    ${isArg ? `if (${better} || q == 0) { acc = v; best = q; }` : `acc = ${combine};`}
  }
  O[i] = ${isArg ? 'best' : 'acc'};
}`
  const meta = stridedMeta(shape, inputs, 5)
  // the reduced elements of every input are evenly spaced in memory
  const dense = inputs.every((_, k) => evenlySpaced(meta, k, shape, outerRank))
  meta.set([outerRank, total, chunks, Number(dense && shape.length > outerRank)], extra)
  const start = (op === 'max' || op === 'argmax' ? LOWEST : HIGHEST)[dtype]
  if (dtype === 'float32') new Float32Array(meta.buffer)[extra + 4] = start
  else meta[extra + 4] = start
  run(
    `reduce:${op}:${dtype}:${inputs.map((x) => x.dtype)}`,
    wgsl,
    meta,
    [...inputs.map((x) => ({ buffer: x.storage.buffer })), { buffer: out.storage.buffer, write: true }],
    out.size,
  )
  let result: Tensor
  if (chunks === 1) result = out.view(outer, out.strides.slice(0, outerRank), 0)
  else result = reduceProduct([out], out.shape, outerRank, dtype, op)
  out.dispose()
  return result
}

/**
 * Reduce `x` over `dims` (all dimensions if undefined) with `op`. With `keepdim` the reduced dimensions stay with size
 * one.
 */
function reduce(x: Tensor, op: Reduction, dims: number | number[] | undefined, keepdim: boolean): Tensor {
  const reduced = normalizeDims(dims, x.rank)
  const kept = x.shape.map((_, d) => d).filter((d) => !reduced.includes(d))
  const order = [...kept, ...reduced]
  const view = x.view(
    order.map((d) => x.shape[d]),
    order.map((d) => x.strides[d]),
    x.offset,
  )
  const out = reduceProduct([view], view.shape, kept.length, x.dtype, op)
  view.dispose()
  if (!keepdim) return out
  const result = out.view(
    x.shape.map((n, d) => (reduced.includes(d) ? 1 : n)),
    x.shape.map((_, d) => (reduced.includes(d) ? 0 : out.strides[kept.indexOf(d)])),
    out.offset,
  )
  out.dispose()
  return result
}

/** Shape of `x` with the dimensions `dims` (all if undefined) set to one. */
const keptShape = (x: Tensor, dims: number | number[] | undefined): number[] => {
  const reduced = normalizeDims(dims, x.rank)
  return x.shape.map((n, d) => (reduced.includes(d) ? 1 : n))
}

/**
 * Sum of the elements over `dims`, as `torch.sum`.
 *
 * Booleans are summed as `int32`; the other dtypes are kept. Long sums are added in chunks, which keeps the rounding
 * error small.
 *
 * @param x - Tensor to reduce.
 * @param dims - Dimensions to sum over, by default all.
 * @param keepdim - Keep the summed dimensions with size one.
 * @returns The sums, with the shape of `x` without the summed dimensions.
 */
export function sum(x: Tensor, dims?: number | number[], keepdim = false): Tensor {
  const input = x.dtype === 'bool' ? cast(x, 'int32') : x
  return record(reduce(input, 'sum', dims, keepdim), [x], (g) => [expand(reshape(g, keptShape(x, dims)), x.shape)], [])
}

/**
 * Arithmetic mean of the elements over `dims`, as `torch.mean`.
 *
 * The result is `float32` or `complex64`; integers and booleans are averaged as `float32`.
 *
 * @param x - Tensor to reduce.
 * @param dims - Dimensions to average over, by default all.
 * @param keepdim - Keep the reduced dimensions with size one.
 */
export function mean(x: Tensor, dims?: number | number[], keepdim = false): Tensor {
  const count = x.size / sizeOf(keptShape(x, dims))
  return div(sum(x, dims, keepdim), count)
}

/**
 * Product of the elements over `dims`, as `torch.prod`.
 *
 * Differentiable, also where elements are zero.
 *
 * @param x - Tensor to reduce.
 * @param dims - Dimensions to multiply over, by default all.
 * @param keepdim - Keep the reduced dimensions with size one.
 */
export function prod(x: Tensor, dims?: number | number[], keepdim = false): Tensor {
  return record(
    reduce(x, 'prod', dims, keepdim),
    [x],
    (g) => {
      // the product of the other elements: that of all with the zeros replaced by one, where no other element is zero
      const zero = cast(eq(x, 0), 'int32')
      const filled = add(x, zero)
      const others = mul(div(prod(filled, dims, true), filled), eq(sum(zero, dims, true), zero))
      return [mulConj(expand(reshape(g, keptShape(x, dims)), x.shape), others)]
    },
    [x],
  )
}

/** `max` or `min` with its gradient. */
function extremum(op: 'max' | 'min') {
  return (x: Tensor, dims?: number | number[], keepdim = false): Tensor => {
    const out = reduce(x, op, dims, keepdim)
    return record(out, [x], (g) => {
      // elements that share the extremum share its gradient, as in PyTorch
      const shape = keptShape(x, dims)
      const ties = cast(eq(x, reshape(out, shape)), g.dtype)
      return [mul(expand(reshape(g, shape), x.shape), div(ties, sum(ties, dims, true)))]
    })
  }
}

/**
 * Largest value over `dims`, as `torch.amax`.
 *
 * Returns the values only; `argmax` gives the positions. A NaN among the elements gives NaN. The gradient is divided
 * evenly among the elements that share the maximum.
 *
 * @param x - Real tensor.
 * @param dims - Dimensions to reduce, by default all.
 * @param keepdim - Keep the reduced dimensions with size one.
 * @throws For complex tensors.
 */
export const max = extremum('max')
/**
 * Smallest value over `dims`, as `torch.amin`.
 *
 * Returns the values only; `argmin` gives the positions. A NaN among the elements gives NaN. The gradient is divided
 * evenly among the elements that share the minimum.
 *
 * @param x - Real tensor.
 * @param dims - Dimensions to reduce, by default all.
 * @param keepdim - Keep the reduced dimensions with size one.
 * @throws For complex tensors.
 */
export const min = extremum('min')

/**
 * Whether any element over `dims` is true or not zero, as `bool`. By default over all dimensions.
 */
export const any = (x: Tensor, dims?: number | number[], keepdim = false): Tensor => reduce(cast(x, 'bool'), 'max', dims, keepdim)
/**
 * Whether all elements over `dims` are true or not zero, as `bool`. By default over all dimensions.
 */
export const all = (x: Tensor, dims?: number | number[], keepdim = false): Tensor => reduce(cast(x, 'bool'), 'min', dims, keepdim)

/**
 * Index of the largest value along `dim`, as `int32`.
 *
 * The first index among equal values. A NaN counts as larger than every number. Not differentiable.
 *
 * @param x - Real tensor.
 * @param dim - Dimension to search along.
 * @param keepdim - Keep the dimension with size one.
 */
export const argmax = (x: Tensor, dim: number, keepdim = false): Tensor => reduce(x, 'argmax', dim, keepdim)
/**
 * Index of the smallest value along `dim`, as `int32`.
 *
 * The first index among equal values. A NaN counts as smaller than every number. Not differentiable.
 *
 * @param x - Real tensor.
 * @param dim - Dimension to search along.
 * @param keepdim - Keep the dimension with size one.
 */
export const argmin = (x: Tensor, dim: number, keepdim = false): Tensor => reduce(x, 'argmin', dim, keepdim)

/**
 * Euclidean norm `sqrt(sum(|x|^2))` over `dims`, by default over all dimensions, as `float32`.
 *
 * The gradient is zero where the norm is zero, as in PyTorch.
 *
 * @param x - Real or complex tensor.
 * @param dims - Dimensions to reduce, by default all.
 * @param keepdim - Keep the reduced dimensions with size one.
 */
export function norm(x: Tensor, dims?: number | number[], keepdim = false): Tensor {
  const squared = sum(square(abs(x)), dims, keepdim)
  const zero = eq(squared, 0)
  return where(zero, 0, sqrt(where(zero, 1, squared)))
}

/**
 * Variance `sum(|x - mean(x)|^2) / (n - correction)` over `dims`, as `torch.var`. Real, also for complex tensors.
 *
 * @param x - Tensor to reduce.
 * @param dims - Dimensions to reduce, by default all.
 * @param keepdim - Keep the reduced dimensions with size one.
 * @param correction - Difference between the number of elements `n` and the divisor: 1 for the unbiased estimate of
 *   Bessel, 0 for the variance of the sample.
 */
export function variance(x: Tensor, dims?: number | number[], keepdim = false, correction = 1): Tensor {
  const count = x.size / sizeOf(keptShape(x, dims))
  const centered = sub(x, mean(x, dims, true))
  return div(sum(square(abs(centered)), dims, keepdim), count - correction)
}

/**
 * Standard deviation over `dims`, the square root of `variance`, as `torch.std`.
 *
 * @param x - Tensor to reduce.
 * @param dims - Dimensions to reduce, by default all.
 * @param keepdim - Keep the reduced dimensions with size one.
 * @param correction - See `variance`.
 */
export const std = (x: Tensor, dims?: number | number[], keepdim = false, correction = 1): Tensor =>
  sqrt(variance(x, dims, keepdim, correction))

/**
 * Contract `operands` whose dimensions are named by `labels` to the dimensions `output`: the sum over the labels
 * missing from `output` of the product of the operands.
 *
 * Dimensions of size one broadcast. A label that is repeated within an operand takes its diagonal. Up to four operands
 * are multiplied and summed by one kernel without an intermediate tensor; more are contracted from the left, two at a
 * time. A product of two matrices is recognised and uses a tiled kernel on the GPU. Operands are not conjugated.
 * Differentiable, except with respect to operands with a repeated label.
 *
 * @param labels - For each operand the label of each of its dimensions.
 * @param output - Labels of the dimensions of the result, in order.
 * @param operands - Tensors to contract. Booleans are used as `int32`.
 * @returns The contraction, with the promoted dtype of the operands.
 * @throws If labels and shapes do not match, or if an output label is not an input label.
 */
export function contract(labels: string[][], output: string[], operands: Tensor[]): Tensor {
  if (operands.length > NAMES.length) {
    const head = [...new Set([...labels[0], ...labels[1]])].filter((l) => output.includes(l) || labels.slice(2).some((ls) => ls.includes(l)))
    return contract([head, ...labels.slice(2)], output, [contract(labels.slice(0, 2), head, operands.slice(0, 2)), ...operands.slice(2)])
  }
  const sizes = new Map<string, number>()
  labels.forEach((ls, k) => {
    if (ls.length !== operands[k].rank) throw new Error(`Operand ${k} has shape [${operands[k].shape}] but labels [${ls}]`)
    ls.forEach((l, d) => {
      const n = operands[k].shape[d]
      const known = sizes.get(l) ?? 1
      if (known !== 1 && n !== 1 && known !== n) throw new Error(`Size of '${l}' is both ${known} and ${n}`)
      sizes.set(l, Math.max(known, n))
    })
  })
  const summed = [...sizes.keys()].filter((l) => !output.includes(l))
  const all = [...output, ...summed]
  const shape = all.map((l) => {
    if (!sizes.has(l)) throw new Error(`Output label '${l}' is not an input label`)
    return sizes.get(l)!
  })
  const views = operands.map((x, k) =>
    x.view(
      shape,
      all.map((l) => labels[k].reduce((s, m, d) => s + (m === l && x.shape[d] !== 1 ? x.strides[d] : 0), 0)),
      x.offset,
    ),
  )
  const out = reduceProduct(views, shape, output.length, promote(...operands.map((x) => (x.dtype === 'bool' ? 'int32' : x.dtype))), 'sum')
  views.forEach((v) => v.dispose())
  const cotangents = (g: Tensor): (() => Tensor)[] =>
    operands.map((x, k) => () => {
      if (new Set(labels[k]).size !== labels[k].length) throw new Error('Gradients of repeated labels are not supported')
      const others = operands.filter((_, j) => j !== k).map((o) => conj(o))
      const otherLabels = labels.filter((_, j) => j !== k)
      // the gradient is summed over the dimensions along which the operand was broadcast
      const available = labels[k].filter((l, d) => x.shape[d] !== 1 && (output.includes(l) || otherLabels.some((ls) => ls.includes(l))))
      const partial = contract([output, ...otherLabels], available, [g, ...others])
      const shape = labels[k].map((l) => (available.includes(l) ? partial.shape[available.indexOf(l)] : 1))
      return expand(reshape(partial, shape), x.shape)
    })
  return record(out, operands, cotangents, operands)
}

/**
 * The labels of one term of an einsum equation. An ellipsis becomes one label `...k` per dimension it covers, numbered
 * from the last, if the `rank` of the operand is given.
 */
function parseTerm(term: string, rank: number | undefined, named: boolean): string[] {
  const tokens = named ? term.trim().split(/\s+/).filter(Boolean) : (term.trim().match(/\.\.\.|[A-Za-z]/g) ?? [])
  const dots = tokens.indexOf('...')
  if (dots < 0) return tokens
  if (rank === undefined) return tokens
  const count = rank - (tokens.length - 1)
  if (count < 0) throw new Error(`Term '${term}' has more labels than the operand has dimensions`)
  return [...tokens.slice(0, dots), ...Array.from({ length: count }, (_, i) => `...${count - i}`), ...tokens.slice(dots + 1)]
}

/**
 * Einstein summation, as `torch.einsum`: the sum over the labels missing from the output of the product of the
 * operands.
 *
 * Accepts single letter labels, `einsum('ij,jk->ik', a, b)`, and named dimensions separated by spaces,
 * `einsum('coils z y x, coils z y x -> z y x', a, b)`. `...` stands for leading dimensions that broadcast. Unlike in
 * PyTorch the output has to be given.
 *
 * @param equation - Terms of the operands separated by commas, `->`, and the term of the result.
 * @param operands - One tensor per term. They are not conjugated.
 * @returns The contraction, see `contract`.
 * @throws If the equation has no `->`, or if its terms do not match the operands.
 */
export function einsum(equation: string, ...operands: Tensor[]): Tensor {
  const [inputs, output] = equation.split('->')
  if (output === undefined) throw new Error(`einsum needs an explicit output: '${equation}'`)
  const terms = inputs.split(',')
  if (terms.length !== operands.length) throw new Error(`'${equation}' has ${terms.length} terms for ${operands.length} operands`)
  const named = [...terms, output].some((t) => /[\w.]\s+[\w.]/.test(t.trim()))
  const labels = terms.map((t, k) => parseTerm(t, operands[k].rank, named))
  const ellipsis = [...new Set(labels.flat().filter((l) => l.startsWith('...')))].sort((x, y) => Number(y.slice(3)) - Number(x.slice(3)))
  const out = parseTerm(output, undefined, named).flatMap((l) => (l === '...' ? ellipsis : [l]))
  return contract(labels, out, operands)
}

/**
 * Matrix product `out[..., i, k] = sum_j a[..., i, j] * b[..., j, k]` over the last two dimensions, as `torch.matmul`
 * for operands with at least two dimensions. The leading dimensions broadcast.
 *
 * @param a - Matrices of shape `(..., n, m)`.
 * @param b - Matrices of shape `(..., m, k)`.
 * @returns Matrices of shape `(..., n, k)`.
 * @throws If an operand has fewer than two dimensions.
 */
export function matmul(a: Tensor, b: Tensor): Tensor {
  const batch = (x: Tensor): string[] => Array.from({ length: x.rank - 2 }, (_, d) => `...${x.rank - 2 - d}`)
  const out = (a.rank > b.rank ? batch(a) : batch(b)).concat(['i', 'k'])
  return contract([[...batch(a), 'i', 'j'], [...batch(b), 'j', 'k']], out, [a, b])
}

/**
 * Sum of `conj(a) * b` over `dims`, by default over all dimensions.
 *
 * Unlike `torch.vdot` the operands may have any shape and broadcast. Operands of the same rank are multiplied and
 * summed by one kernel.
 *
 * @param a - First operand, which is conjugated.
 * @param b - Second operand.
 * @param dims - Dimensions to sum over, by default all.
 * @param keepdim - Keep the summed dimensions with size one.
 * @throws If lists differ in length.
 */
export function vdot(a: Tensor | Tensor[], b: Tensor | Tensor[], dims?: number | number[], keepdim = false): Tensor {
  if (!(a instanceof Tensor) || !(b instanceof Tensor)) {
    const [as, bs] = [[a].flat(), [b].flat()]
    if (as.length !== bs.length) throw new Error('Both arguments need the same number of tensors')
    return as.map((x, k) => vdot(x, bs[k], dims, keepdim)).reduce((x, y) => add(x, y))
  }
  if (a.rank !== b.rank || keepdim) return sum(mulConj(b, a), dims, keepdim)
  // a single kernel multiplies and sums
  const labels = a.shape.map((_, d) => `${d}`)
  const reduced = normalizeDims(dims, a.rank).map(String)
  return contract([labels, labels], labels.filter((l) => !reduced.includes(l)), [conj(a), b])
}

/**
 * Cumulative sum along `dim`, as `torch.cumsum`: element `i` is the sum of the elements `0` to `i`.
 *
 * @param x - Tensor to sum.
 * @param dim - Dimension to sum along.
 * @returns A tensor of the shape of `x`. Booleans are summed as `int32`.
 */
export function cumsum(x: Tensor, dim: number): Tensor {
  const d = normalizeDim(dim, x.rank)
  const still = x.shape.slice(d + 1).map((): [number, number] => [0, 0])
  let out = x.dtype === 'bool' ? cast(x, 'int32') : x
  // adding the tensor shifted by `width`: each element then holds the sum of the up to `2 * width` elements that end at it
  for (let width = 1; width < x.shape[d]; width *= 2) out = add(out, pad(out, [[width, -width], ...still]))
  return out
}
