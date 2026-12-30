/** Sliding window views of tensors. */
import { record } from './tensor.ts'
import type { Tensor } from './tensor.ts'
import { normalizeDims } from './views.ts'

/** Options of `slidingWindow` and `slidingWindowAdjoint`. Single numbers hold for all of `dims`. */
export interface SlidingWindowOptions {
  /** Dimensions the window slides over, by default all. */
  dims?: number | readonly number[]
  /** Step between windows, by default 1. `null` uses the window shape, i.e. windows that do not overlap. */
  stride?: number | readonly number[] | null
  /** Spacing between the elements of a window. */
  dilation?: number | readonly number[]
}

/** The parameters of sliding windows with one entry per dimension the window slides over. */
interface Windows {
  dims: number[]
  windowShape: number[]
  stride: number[]
  dilation: number[]
}

/** Dimensions, window shape, stride and dilation as lists of the same length, checked to be positive. */
function normalize(rank: number, windowShape: number | readonly number[], options: SlidingWindowOptions): Windows {
  const dims = normalizeDims(options.dims, rank)
  const each = (value: number | readonly number[]): number[] => (typeof value === 'number' ? dims.map(() => value) : [...value])
  const window = each(windowShape)
  const stride = options.stride === null ? window : each(options.stride ?? 1)
  const dilation = each(options.dilation ?? 1)
  if ([window, stride, dilation].some((param) => param.length !== dims.length)) {
    throw new Error(`Length mismatch: windowShape, stride, and dilation must all have length ${dims.length}`)
  }
  if (window.some((w) => w <= 0)) throw new Error('windowShape must be positive')
  if (stride.some((s) => s <= 0)) throw new Error('stride must be positive')
  if (dilation.some((d) => d <= 0)) throw new Error('dilation must be positive')
  return { dims, windowShape: window, stride, dilation }
}

/**
 * Sliding window view of a tensor.
 *
 * Dimensions counting the windows are added at the front, and the dimensions the window slides over are replaced by
 * window dimensions: an input `(d0, d1, d2, d3, d4)` with `dims = [1, 3]` and `windowShape = [k1, k3]` gives
 * `(windows1, windows3, d0, k1, d2, k3, d4)`. Differentiable; the adjoint is `slidingWindowAdjoint`.
 *
 * @param x - Tensor to create sliding windows from.
 * @param windowShape - Size of the window along each of `options.dims`, or one size for all.
 * @param options - Dimensions, stride and dilation, see `SlidingWindowOptions`.
 * @returns A view of `x`, without a copy.
 * @throws If a parameter is not positive, the lengths do not match or a dimension is smaller than the window.
 */
export function slidingWindow(x: Tensor, windowShape: number | readonly number[], options: SlidingWindowOptions = {}): Tensor {
  const { dims, windowShape: window, stride, dilation } = normalize(x.rank, windowShape, options)
  const counts = dims.map((ax, i) => {
    const count = Math.floor((x.shape[ax] - (dilation[i] * (window[i] - 1) + 1)) / stride[i]) + 1
    if (count <= 0) {
      throw new Error(
        `Dimension ${ax} with size ${x.shape[ax]} is too small for windowSize=${window[i]}, dilation=${dilation[i]}, stride=${stride[i]}`,
      )
    }
    return count
  })
  const at = (ax: number): number => dims.indexOf(ax)
  const shape = [...counts, ...x.shape.map((n, ax) => (at(ax) < 0 ? n : window[at(ax)]))]
  const strides = [...dims.map((ax, i) => x.strides[ax] * stride[i]), ...x.strides.map((s, ax) => (at(ax) < 0 ? s : s * dilation[at(ax)]))]
  const size = dims.map((ax) => x.shape[ax])
  return record(x.view(shape, strides, x.offset), [x], (g) => [slidingWindowAdjoint(g, size, window, { dims, stride, dilation })], [])
}

/**
 * Adjoint of `slidingWindow`: sum windows of shape `(*windows, ..., *windowShape, ...)` into a tensor with the sizes
 * `size` along `dims`. Elements that several windows cover are summed.
 *
 * @param windows - Tensor of the shape of a result of `slidingWindow`.
 * @param size - Sizes of the result along the dimensions the window slides over.
 * @param windowShape - The window shape that was given to `slidingWindow`.
 * @param options - The options that were given to `slidingWindow`.
 * @returns A tensor of the shape of the input of `slidingWindow`.
 * @throws If the number of windows does not fit `size`.
 */
export function slidingWindowAdjoint(
  windows: Tensor,
  size: readonly number[],
  windowShape: number | readonly number[],
  options: SlidingWindowOptions = {},
): Tensor {
  const rank = options.dims === undefined ? windows.rank / 2 : windows.rank - [options.dims].flat().length
  const { dims, windowShape: window, stride, dilation } = normalize(rank, windowShape, options)
  return dims.reduce((assembled, ax, i) => {
    const count = assembled.shape[0]
    const position = dims.length - 1 - i + ax
    const indices = Int32Array.from({ length: count * window[i] }, (_, j) => Math.floor(j / window[i]) * stride[i] + (j % window[i]) * dilation[i])
    if (indices.some((index) => index >= size[i])) {
      throw new Error(`Number of windows ${count} does not fit the size ${size[i]} of dimension ${ax}`)
    }
    return assembled
      .moveaxis(0, position)
      .flatten(position, position + 1)
      .indexAdd(position, indices, size[i])
  }, windows)
}
