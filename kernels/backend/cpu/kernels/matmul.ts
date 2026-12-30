/**
 * Matrix products `out[i, k] = sum_j x[i, j] y[k, j]` of strided operands, with any number of leading dimensions.
 *
 * The job has the layout of `strided.ts` with the shape `(..., i, k, j)` and is split over the rows `(..., i)`.
 * A thread copies a block of `y` into its work memory as contiguous rows over `k`, which then stays in the cache
 * while every row of the result gets its sums over the `j` of the block, four of them at a time.
 */
import { THREAD, arg, partStart } from './runtime'
import { PARAMS, RANK, COUNT, SHAPE, pointer, seek, step } from './strided'

const WORK = PARAMS
const WORK_BYTES = PARAMS + 1
/** Bytes of a row of the block, a multiple of 16, and its number of rows, a multiple of four. */
const ROW = PARAMS + 2
const ROWS = PARAMS + 3
const COMPLEX = PARAMS + 4

/** Copy `bytes` bytes of elements of `size` bytes that are `stride` bytes apart to a contiguous row. */
function gather(target: usize, source: usize, stride: usize, bytes: usize, size: usize): void {
  let v: usize = 0
  if (stride == size) for (; v + 16 <= bytes; v += 16) v128.store(target + v, v128.load(source + v))
  for (; v < bytes; v += 4) store<u32>(target + v, load<u32>(source + (v / size) * stride + (v & (size - 1))))
}

/** `x` or zero beyond the end of a row. */
// @ts-ignore: decorator
@inline
function factor(x: usize, inside: bool): v128 {
  return inside ? v128.load32_splat(x) : f32x4.splat(0)
}

/** Sums over `count` real `x[j] y[j, :]` with the rows of `y` at `block`. */
function sumsReal(sums: usize, block: usize, row: usize, x: usize, stride: usize, count: i32): void {
  for (let v: usize = 0; v < row; v += 16) v128.store(sums + v, f32x4.splat(0))
  for (let j = 0; j < count; j += 4, block += 4 * row, x += 4 * stride) {
    const x0 = factor(x, true)
    const x1 = factor(x + stride, j + 1 < count)
    const x2 = factor(x + 2 * stride, j + 2 < count)
    const x3 = factor(x + 3 * stride, j + 3 < count)
    for (let v: usize = 0; v < row; v += 16) {
      const p = block + v
      const first = f32x4.add(f32x4.mul(x0, v128.load(p)), f32x4.mul(x1, v128.load(p + row)))
      const second = f32x4.add(f32x4.mul(x2, v128.load(p + 2 * row)), f32x4.mul(x3, v128.load(p + 3 * row)))
      v128.store(sums + v, f32x4.add(v128.load(sums + v), f32x4.add(first, second)))
    }
  }
}

/** `(-im, im)` of the complex number at `x` twice. */
// @ts-ignore: decorator
@inline
function imaginary(x: usize, inside: bool): v128 {
  return v128.xor(factor(x + 4, inside), i32x4(0x80000000, 0, 0x80000000, 0))
}

/** `y` times the complex number with the parts `re` and `im`, for two `y` per vector. */
// @ts-ignore: decorator
@inline
function scaled(y: v128, re: v128, im: v128): v128 {
  return f32x4.add(f32x4.mul(y, re), f32x4.mul(v128.shuffle<f32>(y, y, 1, 0, 3, 2), im))
}

/** Sums over `count` complex `x[j] y[j, :]` with the rows of `y` at `block`. */
function sumsComplex(sums: usize, block: usize, row: usize, x: usize, stride: usize, count: i32): void {
  for (let v: usize = 0; v < row; v += 16) v128.store(sums + v, f32x4.splat(0))
  for (let j = 0; j < count; j += 2, block += 2 * row, x += 2 * stride) {
    const re0 = factor(x, true)
    const im0 = imaginary(x, true)
    const re1 = factor(x + stride, j + 1 < count)
    const im1 = imaginary(x + stride, j + 1 < count)
    for (let v: usize = 0; v < row; v += 16) {
      const terms = f32x4.add(scaled(v128.load(block + v), re0, im0), scaled(v128.load(block + row + v), re1, im1))
      v128.store(sums + v, f32x4.add(v128.load(sums + v), terms))
    }
  }
}

/** Part `part` of `parts` of a matrix product job: the rows `(..., i)` of the result in this part. */
export function matmul(job: usize, part: i32, parts: i32): void {
  const rank = arg(job, RANK)
  const ni = arg(job, SHAPE + rank - 3)
  const nk = arg(job, SHAPE + rank - 2)
  const nj = arg(job, SHAPE + rank - 1)
  const complex = arg(job, COMPLEX) != 0
  const size: usize = complex ? 8 : 4
  const row = <usize>arg(job, ROW)
  const rows = arg(job, ROWS)
  const block = <usize>arg(job, WORK) + THREAD * <usize>arg(job, WORK_BYTES)
  const sums = block + <usize>rows * row
  const end = partStart(arg(job, COUNT), part + 1, parts)
  for (let i = partStart(arg(job, COUNT), part, parts); i < end; ) {
    const batch = i / ni
    const from = i - batch * ni
    const to = min(ni, from + end - i)
    i += to - from
    seek(job, 3, batch, 0, rank - 3, true)
    for (let k: usize = 0; k < <usize>nk; k += row / size) {
      const bytes = min(row, (<usize>nk - k) * size)
      for (let j = 0; j < nj; j += rows) {
        const count = min(rows, nj - j)
        const y = pointer(1) + k * step(job, 1, rank - 2) + <usize>j * step(job, 1, rank - 1)
        for (let q = 0; q < count; q++) gather(block + <usize>q * row, y + <usize>q * step(job, 1, rank - 1), step(job, 1, rank - 2), bytes, size)
        // rows beyond the last one are zero, as they are part of the sums
        for (let v = <usize>count * row; v < <usize>((count + 3) & ~3) * row; v += 16) v128.store(block + v, f32x4.splat(0))
        for (let r = from; r < to; r++) {
          const x = pointer(0) + <usize>r * step(job, 0, rank - 3) + <usize>j * step(job, 0, rank - 1)
          const target = pointer(2) + <usize>r * step(job, 2, rank - 3) + k * size
          if (complex) sumsComplex(sums, block, row, x, step(job, 0, rank - 1), count)
          else sumsReal(sums, block, row, x, step(job, 0, rank - 1), count)
          if (j == 0) gather(target, sums, size, bytes, size)
          else for (let v: usize = 0; v < bytes; v += 4) store<f32>(target + v, load<f32>(target + v) + load<f32>(sums + v))
        }
      }
    }
  }
}
