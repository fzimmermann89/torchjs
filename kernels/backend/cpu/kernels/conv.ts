/**
 * Convolution and its transpose by rows of the result along its last dimension.
 *
 * The job has the arguments of a translated kernel, with the number of rows as its count, and reads the meta
 * buffer of the WGSL kernel of `tensor/conv.ts`. For a row, each kernel element and summed channel adds its
 * weight times a row of the input to the result, as far as the kernel element lies inside of the input.
 */
import { arg, frames, partStart } from './runtime'

const MODE = 8
const ROWS = 9
const META = 10
/** Positions in the meta buffer: counts and offsets, then twelve integers per entry. */
const RANK = 2
const SHAPE = 12
const STEP = 24
const DIM = 36
const SIZE = 48
const STRIDE = 60
const PAD = 72
const DILATION = 84
const LENGTH = 96
const XSTRIDE = 108
/** Inputs and weights: both real, complex inputs with real weights, both complex. */
const COMPLEX_INPUT = 1
const COMPLEX = 2
const TRANSPOSED = 4

/** `ceil(a / b)` for positive `b`. */
// @ts-ignore: decorator
@inline
function ceilDiv(a: i32, b: i32): i32 {
  return a >= 0 ? (a + b - 1) / b : -(-a / b)
}

/** Add `w` times `n` elements from `x` to those at `out`, with steps in bytes. */
function axpy(out: usize, outStep: usize, x: usize, xStep: usize, w: usize, n: i32, mode: i32): void {
  const size: usize = mode ? 8 : 4
  if (mode == COMPLEX) {
    const re = v128.load32_splat(w)
    const im = v128.xor(v128.load32_splat(w, 4), i32x4(0x80000000, 0, 0x80000000, 0))
    if (outStep == 8 && xStep == 8) {
      for (; n >= 2; n -= 2, out += 16, x += 16) {
        const value = v128.load(x)
        v128.store(out, f32x4.add(v128.load(out), f32x4.add(f32x4.mul(value, re), f32x4.mul(v128.shuffle<f32>(value, value, 1, 0, 3, 2), im))))
      }
    }
    for (; n > 0; n--, out += outStep, x += xStep) {
      const value = v128.load64_zero(x)
      v128.store64_lane(out, f32x4.add(v128.load64_zero(out), f32x4.add(f32x4.mul(value, re), f32x4.mul(v128.shuffle<f32>(value, value, 1, 0, 3, 2), im))), 0)
    }
    return
  }
  const weight = v128.load32_splat(w)
  if (outStep == size && xStep == size) {
    let floats = mode ? n << 1 : n
    for (; floats >= 8; floats -= 8, out += 32, x += 32) {
      v128.store(out, f32x4.add(v128.load(out), f32x4.mul(weight, v128.load(x))))
      v128.store(out, f32x4.add(v128.load(out, 16), f32x4.mul(weight, v128.load(x, 16))), 16)
    }
    n = mode ? floats >> 1 : floats
  }
  const scale = load<f32>(w)
  for (; n > 0; n--, out += outStep, x += xStep) {
    store<f32>(out, load<f32>(out) + scale * load<f32>(x))
    if (mode) store<f32>(out, load<f32>(out, 4) + scale * load<f32>(x, 4), 4)
  }
}

/**
 * Part `part` of `parts` of a convolution job: the rows of the result in this part, each as the sum over kernel
 * elements and summed channels.
 */
export function conv(job: usize, part: i32, parts: i32): void {
  const mode = arg(job, MODE) & 3
  const transposed = (arg(job, MODE) & TRANSPOSED) != 0
  const M = <usize>arg(job, META)
  const X = <usize>arg(job, META + 1)
  const W = <usize>arg(job, META + 2)
  const O = <usize>arg(job, META + 3)
  const rank = arg(M, RANK)
  const spatial = arg(M, RANK + 1)
  const channel = arg(M, RANK + 2)
  const summed = arg(M, RANK + 3)
  const taps = arg(M, RANK + 4)
  const last = rank - 1
  const n = arg(M, SHAPE + last)
  const xSize: usize = mode ? 8 : 4
  const wSize: usize = mode == COMPLEX ? 8 : 4
  // the spatial dimension that is the last one of the result, if any
  let along = -1
  for (let j = 0; j < spatial; j++) if (arg(M, DIM + j) == last) along = j
  const coord = frames()
  const end = partStart(arg(job, ROWS), part + 1, parts)
  for (let row = partStart(arg(job, ROWS), part, parts); row < end; row++) {
    let rest = row
    let base = arg(M, RANK + 5)
    for (let d = last - 1; d >= 0; d--) {
      const c = rest % arg(M, SHAPE + d)
      rest /= arg(M, SHAPE + d)
      store<i32>(coord + (<usize>d << 2), c)
      base += c * arg(M, STEP + d)
    }
    const out = O + <usize>row * <usize>n * xSize
    memory.fill(out, 0, <usize>n * xSize)
    const weights = arg(M, RANK + 6) + load<i32>(coord + (<usize>channel << 2)) * arg(M, RANK + 8)
    for (let t = 0; t < taps; t++) {
      let tap = t
      let position = base
      // elements `from, from + step, ...` of the row, `count` of them, read the input with `xStep` from `position`
      let from = 0
      let step = 1
      let count = n
      let xStep = arg(M, STEP + last)
      for (let j = spatial - 1; j >= 0 && count > 0; j--) {
        const m = tap % arg(M, SIZE + j)
        tap /= arg(M, SIZE + j)
        const stride = arg(M, STRIDE + j)
        const shift = m * arg(M, DILATION + j) - arg(M, PAD + j)
        const length = arg(M, LENGTH + j)
        if (j == along) {
          // the indices `u` of the input that the row reaches, at the elements `u * stride + shift` or `(u - shift) / stride`
          const low = transposed ? max(0, ceilDiv(-shift, stride)) : max(0, shift)
          const high = transposed ? min(length, ceilDiv(n - shift, stride)) : min(length, shift + (n - 1) * stride + 1)
          if (transposed) {
            from = low * stride + shift
            step = stride
            count = high - low
            xStep = arg(M, XSTRIDE + j)
            position += low * xStep
          } else {
            from = ceilDiv(low - shift, stride)
            count = ceilDiv(high - shift, stride) - from
            position += (from * stride + shift) * arg(M, XSTRIDE + j)
          }
        } else if (transposed) {
          const q = load<i32>(coord + (<usize>arg(M, DIM + j) << 2)) - shift
          if (q < 0 || q % stride != 0 || q / stride >= length) count = 0
          position += (q / stride) * arg(M, XSTRIDE + j)
        } else {
          const q = load<i32>(coord + (<usize>arg(M, DIM + j) << 2)) * stride + shift
          if (q < 0 || q >= length) count = 0
          position += shift * arg(M, XSTRIDE + j)
        }
      }
      if (count <= 0) continue
      for (let k = 0; k < summed; k++) {
        const w = W + <usize>(weights + k * arg(M, RANK + 9) + t) * wSize
        axpy(out + <usize>from * xSize, <usize>step * xSize, X + <usize>(position + k * arg(M, RANK + 7)) * xSize, <usize>xStep * xSize, w, count, mode)
      }
    }
  }
}
