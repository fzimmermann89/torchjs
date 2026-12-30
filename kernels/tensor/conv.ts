/** N-dimensional convolution, its transpose, and padding with boundary modes. */
import { META_HEADER, defineKernels, kernelHead, product, run } from '../backend/device.ts'
import { isFloating, promote, wgslCast, wgslType } from './dtype.ts'
import type { DType } from './dtype.ts'
import { indexAdd, indexSelect } from './gather.ts'
import { PRELUDE, cast, conj, contiguous, where } from './map.ts'
import { MAX_RANK, Tensor, record, tidy } from './tensor.ts'
import { narrow, normalizeDim, normalizeDims, pad, ones, permute, reshape, squeeze, unsqueeze } from './views.ts'

/** Padding of each spatial dimension: one width for both sides or `[before, after]`. A number holds for all. */
export type ConvPadding = number | readonly (number | readonly [number, number])[]

/** Options of `conv`, which describe where the kernel is applied. */
export interface ConvOptions {
  /** Spatial dimensions of the input, in the order of the spatial dimensions of the kernel. By default the last ones. */
  dims?: readonly number[]
  /**
   * Dimension of the channels. With it the kernel has shape `(out, in, *size)` and mixes channels; without it
   * the kernel has shape `(*size)` and is applied to all elements of the other dimensions alike.
   */
  channelDim?: number
  /** Step between kernel positions, per spatial dimension or for all. */
  stride?: number | readonly number[]
  /** Spacing of the kernel elements, per spatial dimension or for all. */
  dilation?: number | readonly number[]
  /** Implicit zero padding of the input. */
  padding?: ConvPadding
}

/** Options of `convTranspose`: those of the convolution that is transposed, and the size of its input. */
export interface ConvTransposeOptions extends ConvOptions {
  /**
   * Sizes of the result along `dims`, i.e. of the input of the convolution that is transposed.
   * By default the smallest size that gives the size of `y`.
   */
  outputSize?: readonly number[]
}

/** The options of a convolution with every entry given per spatial dimension. */
interface Geometry {
  dims: number[]
  channelDim: number
  size: number[]
  stride: number[]
  dilation: number[]
  padding: [number, number][]
}

/**
 * The options of a convolution of a tensor of `rank` dimensions with `kernel` of shape `(out, in, *size)`, with
 * defaults filled in and dimensions normalised.
 */
function geometry(rank: number, kernel: Tensor, options: ConvOptions): Geometry {
  const size = kernel.shape.slice(2)
  const n = size.length
  const dims = (options.dims ?? size.map((_, j) => j - n)).map((d) => normalizeDim(d, rank))
  const channelDim = normalizeDim(options.channelDim ?? 0, rank)
  if (dims.length !== n) throw new Error(`Got ${dims.length} dims for a kernel with ${n} spatial dimensions`)
  if (new Set([...dims, channelDim]).size !== n + 1) throw new Error('dims and channelDim have to be distinct')
  const each = (value: number | readonly number[] = 1): number[] => size.map((_, j) => (typeof value === 'number' ? value : value[j]))
  const padding = size.map((_, j): [number, number] => {
    const p = typeof options.padding === 'object' ? options.padding[j] : (options.padding ?? 0)
    return typeof p === 'number' ? [p, p] : [p[0], p[1]]
  })
  return { dims, channelDim, size, stride: each(options.stride), dilation: each(options.dilation), padding }
}

/**
 * Positions in the meta buffer of the kernel: the shape of the result, the step of the input position along each
 * dimension of the result, and twelve entries per parameter of the spatial dimensions.
 */
const SHAPE = META_HEADER + 10
const STEP = SHAPE + MAX_RANK
const SPATIAL = STEP + MAX_RANK
const [DIM, SIZE, STRIDE, PAD, DILATION, LENGTH, XSTRIDE] = Array.from({ length: 7 }, (_, k) => SPATIAL + k * MAX_RANK)

/** The dtypes of input and kernel that have a kernel. Others are converted to the dtype of the result. */
const DTYPES: [DType, DType][] = [['int32', 'int32'], ...product(['float32', 'complex64'], ['float32', 'complex64'])]

/**
 * Sum over the kernel elements and the summed channel for output element `i`, of a convolution or its transpose.
 */
const kernel = defineKernels(
  'conv',
  [false, true].flatMap((transposed) => DTYPES.map(([x, w]): [boolean, DType, DType] => [transposed, x, w])),
  (transposed, x, w) => {
    const dtype = promote(x, w)
    let locate = `let q = coord[M[${DIM} + j]] * M[${STRIDE} + j] - M[${PAD} + j] + m * M[${DILATION} + j];
      if (q < 0 || q >= M[${LENGTH} + j]) { inside = false; break; }
      pos += (m * M[${DILATION} + j] - M[${PAD} + j]) * M[${XSTRIDE} + j];`
    if (transposed) {
      locate = `let q = coord[M[${DIM} + j]] + M[${PAD} + j] - m * M[${DILATION} + j];
      if (q < 0 || q % M[${STRIDE} + j] != 0 || q / M[${STRIDE} + j] >= M[${LENGTH} + j]) { inside = false; break; }
      pos += (q / M[${STRIDE} + j]) * M[${XSTRIDE} + j];`
    }
    return `${PRELUDE}
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<${wgslType(x)}>;
@group(0) @binding(2) var<storage, read> W: array<${wgslType(w)}>;
@group(0) @binding(3) var<storage, read_write> O: array<${wgslType(dtype)}>;`)}
  var coord: array<i32, ${MAX_RANK}>;
  var rem = i;
  var base = M[${META_HEADER + 5}];
  for (var d = M[${META_HEADER}] - 1; d >= 0; d--) {
    coord[d] = rem % M[${SHAPE} + d];
    rem = rem / M[${SHAPE} + d];
    base += coord[d] * M[${STEP} + d];
  }
  let wbase = M[${META_HEADER + 6}] + coord[M[${META_HEADER + 2}]] * M[${META_HEADER + 8}];
  var acc = ${wgslType(dtype)}();
  for (var t = 0; t < M[${META_HEADER + 4}]; t++) {
    var tap = t;
    var pos = base;
    var inside = true;
    for (var j = M[${META_HEADER + 1}] - 1; j >= 0; j--) {
      let m = tap % M[${SIZE} + j];
      tap = tap / M[${SIZE} + j];
      ${locate}
    }
    if (!inside) { continue; }
    for (var k = 0; k < M[${META_HEADER + 3}]; k++) {
      let a = ${wgslCast(`W[wbase + k * M[${META_HEADER + 9}] + t]`, w, dtype)};
      let b = ${wgslCast(`X[pos + k * M[${META_HEADER + 7}]]`, x, dtype)};
      acc += ${dtype === 'complex64' ? 'cmul(a, b)' : 'a * b'};
    }
  }
  O[i] = acc;
}`
  },
)

/**
 * Sum of kernel times input over the kernel elements and the summed channel for each output element.
 *
 * `x` has the summed channels along the channel dimension, `w` is contiguous with shape `(out, in, *size)`.
 */
function correlate(transposed: boolean, x: Tensor, w: Tensor, g: Geometry, shape: number[]): Tensor {
  const dtype = promote(x.dtype, w.dtype, 'int32')
  if (!isFloating(x.dtype) || !isFloating(w.dtype)) [x, w] = [cast(x, dtype), cast(w, dtype)]
  const out = Tensor.empty(shape, dtype)
  const taps = g.size.reduce((a, b) => a * b, 1)
  const [outChannels, inChannels] = w.shape
  const meta = new Int32Array(XSTRIDE + MAX_RANK)
  const summed = transposed ? outChannels : inChannels
  const strides = transposed ? [taps, inChannels * taps] : [inChannels * taps, taps]
  meta.set([shape.length, g.dims.length, g.channelDim, summed, taps, x.offset, w.offset, x.strides[g.channelDim], ...strides], META_HEADER)
  meta.set(shape, SHAPE)
  meta.set(
    x.strides.map((s, d) => {
      if (d === g.channelDim) return 0
      const j = g.dims.indexOf(d)
      if (j < 0) return s
      return transposed ? 0 : s * g.stride[j]
    }),
    STEP,
  )
  g.dims.forEach((d, j) => {
    const values = [d, g.size[j], g.stride[j], g.padding[j][0], g.dilation[j], x.shape[d], x.strides[d]]
    values.forEach((v, k) => (meta[SPATIAL + k * MAX_RANK + j] = v))
  })
  run(...kernel(transposed, x.dtype, w.dtype), meta, [{ buffer: x.storage.buffer }, { buffer: w.storage.buffer }, { buffer: out.storage.buffer, write: true }], out.size, taps * summed)
  return out
}

/** `x` as `(batch, channels, *spatial)` with all other dimensions flattened into the first. */
function batched(x: Tensor, g: Geometry): Tensor {
  const other = x.shape.map((_, d) => d).filter((d) => d !== g.channelDim && !g.dims.includes(d))
  const moved = permute(x, [...other, g.channelDim, ...g.dims])
  return reshape(moved, [-1, ...moved.shape.slice(other.length)])
}

/** `sum(conj(x[batch, in, c * stride - padding + m * dilation]) * y[batch, out, c])` as `(out, in, *m)`. */
export function kernelCotangent(x: Tensor, y: Tensor, g: Geometry): Tensor {
  const n = g.size.length
  const spatial = g.size.map((_, j) => 2 + j)
  const full = conv(conj(batched(x, g)), permute(batched(y, g), [1, 0, ...spatial]), {
    dims: spatial,
    channelDim: 0,
    stride: g.dilation,
    dilation: g.stride,
    padding: g.padding,
  })
  return g.size.reduce((cropped, size, j) => narrow(cropped, j - n, 0, size), full)
}

/** Add the channel dimension that a kernel of shape `(*size)` leaves out. */
function withChannel<O extends ConvOptions>(x: Tensor, kernel: Tensor, options: O): [Tensor, Tensor, O] {
  const dims = (options.dims ?? kernel.shape.map((_, j) => j - kernel.rank)).map((d) => normalizeDim(d, x.rank) + 1)
  return [unsqueeze(x, 0), reshape(kernel, [1, 1, ...kernel.shape]), { ...options, dims, channelDim: 0 }]
}

/**
 * N-dimensional cross-correlation of `x` with `kernel` along `dims`, as `torch.nn.functional.conv*d`, for any number of
 * spatial dimensions and with the channels along any dimension.
 *
 * `out[o, n] = sum_i sum_m kernel[o, i, m] * x[i, n * stride - padding + m * dilation]`, where the kernel is not
 * conjugated and values outside of `x` are zero. All dimensions of `x` other than `dims` and `channelDim` are batch
 * dimensions and keep their position. Differentiable with respect to `x` and `kernel`.
 *
 * There are no groups and no bias. If `x` and `kernel` are both integers the result is `int32`; otherwise it has the
 * promoted floating dtype of `x` and `kernel`.
 *
 * @param x - Input.
 * @param kernel - Kernel of shape `(out, in, *size)` if `options.channelDim` is given, and `(*size)` otherwise.
 * @param options - Dimensions, stride, dilation and padding, see `ConvOptions`.
 * @returns The result. Along each spatial dimension its size is
 *   `floor((n + padding - dilation * (size - 1) - 1) / stride) + 1` with the total `padding` of both sides; with
 *   `channelDim` that dimension has size `out`.
 * @throws If the options do not fit the kernel, or the channels of `x` those of the kernel.
 */
export function conv(x: Tensor, kernel: Tensor, options: ConvOptions = {}): Tensor {
  if (options.channelDim === undefined) return tidy(() => squeeze(conv(...withChannel(x, kernel, options)), 0))
  const g = geometry(x.rank, kernel, options)
  if (x.shape[g.channelDim] !== kernel.shape[1]) {
    throw new Error(`Input has ${x.shape[g.channelDim]} channels but the kernel [${kernel.shape}] needs ${kernel.shape[1]}`)
  }
  const shape = [...x.shape]
  shape[g.channelDim] = kernel.shape[0]
  g.dims.forEach((d, j) => {
    const span = x.shape[d] + g.padding[j][0] + g.padding[j][1] - g.dilation[j] * (g.size[j] - 1) - 1
    shape[d] = Math.max(0, Math.floor(span / g.stride[j]) + 1)
  })
  const out = tidy(() => correlate(false, x, contiguous(kernel.detach()), g, shape))
  const outputSize = g.dims.map((d) => x.shape[d])
  return record(out, [x, kernel], (grad) => [
    x.requiresGrad ? convTranspose(grad, conj(kernel), { ...g, outputSize }) : null,
    kernel.requiresGrad ? kernelCotangent(x, grad, g) : null,
  ], [x, kernel])
}

/**
 * Transpose of `conv` with respect to its input, as `torch.nn.functional.conv_transpose*d`.
 *
 * `out[i, n] = sum_o sum_m kernel[o, i, m] * y[o, c]` over all `c` with `c * stride - padding + m * dilation = n`.
 * `kernel` and the options are those of the convolution; with `conj(kernel)` this is its adjoint. Note that PyTorch
 * expects the kernel of a transposed convolution as `(in, out, *size)` of the transposed operation, which is the same
 * layout. Differentiable with respect to `y` and `kernel`.
 *
 * @param y - Input, of the shape of a result of the convolution.
 * @param kernel - Kernel of the convolution: `(out, in, *size)` if `options.channelDim` is given, and `(*size)`
 *   otherwise.
 * @param options - The options of the convolution, and `outputSize`.
 * @returns The result, of the shape of an input of the convolution.
 * @throws If the options do not fit the kernel, or the channels of `y` those of the kernel.
 */
export function convTranspose(y: Tensor, kernel: Tensor, options: ConvTransposeOptions = {}): Tensor {
  if (options.channelDim === undefined) return tidy(() => squeeze(convTranspose(...withChannel(y, kernel, options)), 0))
  const g = geometry(y.rank, kernel, options)
  if (y.shape[g.channelDim] !== kernel.shape[0]) {
    throw new Error(`Input has ${y.shape[g.channelDim]} channels but the kernel [${kernel.shape}] needs ${kernel.shape[0]}`)
  }
  const shape = [...y.shape]
  shape[g.channelDim] = kernel.shape[1]
  g.dims.forEach((d, j) => {
    const smallest = (y.shape[d] - 1) * g.stride[j] - g.padding[j][0] - g.padding[j][1] + g.dilation[j] * (g.size[j] - 1) + 1
    shape[d] = options.outputSize?.[j] ?? smallest
  })
  const out = tidy(() => correlate(true, y, contiguous(kernel.detach()), g, shape))
  return record(out, [y, kernel], (grad) => [
    y.requiresGrad ? conv(grad, conj(kernel), g) : null,
    kernel.requiresGrad ? conj(kernelCotangent(grad, y, g)) : null,
  ], [y, kernel])
}

/**
 * How `padNd` fills new elements: with a constant (`'constant'`), periodically (`'circular'`), mirrored at the edge
 * without repeating the edge element (`'reflect'`), or with the edge element (`'replicate'`). The names are those of
 * `torch.nn.functional.pad`.
 */
export type PadMode = 'constant' | 'circular' | 'reflect' | 'replicate'

/** Options of `padNd` and `adjointPadNd`. */
export interface PadOptions {
  /** Dimensions to pad, one per entry of the widths. By default the last ones. */
  dims?: readonly number[]
  /** Values of the new elements: a constant, periodic, mirrored without repeating the edge, or the edge value. */
  mode?: PadMode
  /** Value for `mode: 'constant'`. */
  value?: number
}

/** Position in a dimension of size `n` that each element of the padded dimension takes its value from. */
function padSource(n: number, [before, after]: readonly [number, number], mode: PadMode): Int32Array {
  const period = Math.max(1, 2 * (n - 1))
  return Int32Array.from({ length: n + before + after }, (_, k) => {
    const i = k - before
    if (mode === 'circular') return ((i % n) + n) % n
    if (mode === 'replicate') return Math.min(Math.max(i, 0), n - 1)
    const r = ((i % period) + period) % period
    return r < n ? r : period - r
  })
}

/** The dimensions that `count` widths refer to: `dims`, normalised, or the last `count` dimensions. */
const padDims = (rank: number, count: number, dims?: readonly number[]): number[] =>
  (dims ?? Array.from({ length: count }, (_, k) => k - count)).map((d) => normalizeDim(d, rank))

/**
 * Pad `x` by `widths[k] = [before, after]` elements along `dims[k]`. Negative widths crop.
 *
 * Unlike `torch.nn.functional.pad`, the widths are listed in the order of `dims`, any number of dimensions can be
 * padded in every mode, and `'reflect'` and `'circular'` may pad by more than the size of the dimension.
 * Differentiable; `adjointPadNd` is the adjoint.
 *
 * @param x - Tensor to pad.
 * @param widths - Elements to add before and after each dimension.
 * @param options - Dimensions, mode and constant value, see `PadOptions`.
 */
export function padNd(x: Tensor, widths: readonly (readonly [number, number])[], options: PadOptions = {}): Tensor {
  const { mode = 'constant', value = 0 } = options
  const dims = padDims(x.rank, widths.length, options.dims)
  if (mode === 'constant') {
    const all = x.shape.map((_, d): readonly [number, number] => widths[dims.indexOf(d)] ?? [0, 0])
    if (value === 0) return pad(x, all)
    return where(pad(ones(x.shape, 'bool'), all), pad(x, all), value)
  }
  return dims.reduce((padded, d, k) => {
    if (widths[k][0] === 0 && widths[k][1] === 0) return padded
    return indexSelect(padded, d, padSource(padded.shape[d], widths[k], mode))
  }, x)
}

/**
 * Adjoint of `padNd`: crops zero padding and adds the other paddings to the elements they were copied from.
 *
 * @param x - Tensor of the shape of a result of `padNd`.
 * @param widths - The widths that were given to `padNd`.
 * @param options - The options that were given to `padNd`. The constant value plays no role.
 * @returns A tensor of the shape of the input of `padNd`.
 */
export function adjointPadNd(x: Tensor, widths: readonly (readonly [number, number])[], options: PadOptions = {}): Tensor {
  const { mode = 'constant' } = options
  const dims = padDims(x.rank, widths.length, options.dims)
  if (mode === 'constant') {
    return pad(
      x,
      x.shape.map((_, d): [number, number] => {
        const [before, after] = widths[dims.indexOf(d)] ?? [0, 0]
        return [-before, -after]
      }),
    )
  }
  return dims.reduceRight((cropped, d, k) => {
    if (widths[k][0] === 0 && widths[k][1] === 0) return cropped
    const n = cropped.shape[d] - widths[k][0] - widths[k][1]
    return indexAdd(cropped, d, padSource(n, widths[k], mode), n)
  }, x)
}

/**
 * Change the shape of `data` by center cropping or symmetric padding.
 *
 * The fftshift centre at `size // 2` of each dimension stays the centre: element `oldSize // 2` of the data ends up at
 * `newSize // 2`.
 *
 * @param data - Data to pad or crop.
 * @param newShape - Desired sizes of the dimensions `dims`.
 * @param dims - Dimensions that `newShape` corresponds to. By default the last `newShape.length` dimensions.
 * @param mode - Mode to use for padding.
 * @param value - Value to use for constant padding.
 * @returns Data padded or cropped to the shape, or `data` itself if it has the shape already.
 * @throws If `newShape` has more entries than `data` has dimensions or not as many as `dims`, or if `dims` has repeated
 *   values.
 */
export function padOrCrop(data: Tensor, newShape: readonly number[], dims?: readonly number[], mode: PadMode = 'constant', value = 0): Tensor {
  if (newShape.length > data.rank) throw new Error('length of new shape should not exceed dimensions of data')
  if (dims !== undefined && newShape.length !== dims.length) throw new Error('length of shape should match length of dim')
  const axes = normalizeDims(dims ?? newShape.map((_, k) => k - newShape.length), data.rank)
  const pad = axes.map((d, k): [number, number] => {
    const before = (newShape[k] >> 1) - (data.shape[d] >> 1)
    return [before, newShape[k] - data.shape[d] - before]
  })
  if (!pad.flat().some(Boolean)) return data
  return padNd(data, pad, { dims: axes, mode, value })
}
