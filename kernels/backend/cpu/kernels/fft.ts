/**
 * Fourier transform of the lines of a contiguous complex tensor along one dimension.
 *
 * A thread copies lines into its scratch memory in the order that the mixed radix transform needs, runs all
 * passes there and copies the result back. Lines along the last dimension are transformed one at a time, with
 * vectors over two neighbouring elements. Lines along another dimension are neighbours in memory and are copied
 * side by side, up to `COLUMNS` of them, with vectors across the lines.
 */
import { THREAD, arg, partStart } from './runtime'

const INPUT = 8
const OUTPUT = 9
const LENGTH = 10
const STRIDE = 11
const LINES = 12
const COLUMNS = 13
const SHIFT = 14
const INVERSE = 15
const SCALE = 16
const TWIDDLES = 17
const ORDER = 18
const WORK = 19
const WORK_BYTES = 20
const PASSES = 21
const FACTORS = 22
/** Bytes that the first passes work on at a time, a part of the first cache. */
const LOCAL: usize = 16384

/** Real part of twiddle factor `j` twice, for two complex numbers. */
// @ts-ignore: decorator
@inline
function real(table: usize, j: i32): v128 {
  return v128.load32_splat(table + (<usize>j << 3))
}

/** Imaginary part of twiddle factor `j` as `(-im, im)` twice. */
// @ts-ignore: decorator
@inline
function imaginary(table: usize, j: i32): v128 {
  return v128.xor(v128.load32_splat(table + (<usize>j << 3), 4), i32x4(0x80000000, 0, 0x80000000, 0))
}

/** `x` times the twiddle factor with the parts `re` and `im`. */
// @ts-ignore: decorator
@inline
function rotate(x: v128, re: v128, im: v128): v128 {
  return f32x4.add(f32x4.mul(x, re), f32x4.mul(v128.shuffle<f32>(x, x, 1, 0, 3, 2), im))
}

/** `-i x`. */
// @ts-ignore: decorator
@inline
function quarter(x: v128): v128 {
  return v128.xor(v128.shuffle<f32>(x, x, 1, 0, 3, 2), i32x4(0, 0x80000000, 0, 0x80000000))
}

/**
 * Pass of radix 2 on the rows `p` and `p + span` of `width` bytes.
 *
 * The table of a pass holds, for each two elements `k` of a row and each power of the twiddle factor, the vectors
 * `(re, re)` and `(-im, im)` of both. `along` a line a vector is two elements and `t` moves through the table. Across
 * lines `t` is at the factor of one element, which holds for all lines. `plain` rows have the factor one.
 */
// @ts-ignore: decorator
@inline
function radix2(p: usize, span: usize, width: usize, t: usize, along: bool, plain: bool): void {
  let re = v128.load64_splat(t)
  let im = v128.load64_splat(t, 16)
  const high = p + span
  for (let v: usize = 0; v < width; v += 16, t += 32) {
    if (along) {
      re = v128.load(t)
      im = v128.load(t, 16)
    }
    let x = v128.load(high + v)
    if (!plain) x = rotate(x, re, im)
    const a = v128.load(p + v)
    v128.store(p + v, f32x4.add(a, x))
    v128.store(high + v, f32x4.sub(a, x))
  }
}

/** Pass of radix 4 on four rows `span` apart. */
// @ts-ignore: decorator
@inline
function radix4(p: usize, span: usize, width: usize, t: usize, along: bool, plain: bool, inverse: bool): void {
  let re1 = v128.load64_splat(t)
  let im1 = v128.load64_splat(t, 16)
  let re2 = v128.load64_splat(t, 32)
  let im2 = v128.load64_splat(t, 48)
  let re3 = v128.load64_splat(t, 64)
  let im3 = v128.load64_splat(t, 80)
  const p2 = p + span * 2
  // the inverse transform exchanges the second and the fourth row of the result
  let p1 = p + span
  let p3 = p2 + span
  if (inverse) {
    p1 = p3
    p3 = p + span
  }
  for (let v: usize = 0; v < width; v += 16, t += 96) {
    if (along) {
      re1 = v128.load(t)
      im1 = v128.load(t, 16)
      re2 = v128.load(t, 32)
      im2 = v128.load(t, 48)
      re3 = v128.load(t, 64)
      im3 = v128.load(t, 80)
    }
    let x1 = v128.load(p + span + v)
    let x2 = v128.load(p2 + v)
    let x3 = v128.load(p2 + span + v)
    if (!plain) {
      x1 = rotate(x1, re1, im1)
      x2 = rotate(x2, re2, im2)
      x3 = rotate(x3, re3, im3)
    }
    const x0 = v128.load(p + v)
    const a = f32x4.add(x0, x2)
    const b = f32x4.sub(x0, x2)
    const c = f32x4.add(x1, x3)
    const e = quarter(f32x4.sub(x1, x3))
    v128.store(p + v, f32x4.add(a, c))
    v128.store(p2 + v, f32x4.sub(a, c))
    v128.store(p1 + v, f32x4.add(b, e))
    v128.store(p3 + v, f32x4.sub(b, e))
  }
}

/**
 * First pass of radix 4 of a line, on four neighbouring elements each, which reads the `n` elements from `input`
 * in the order of `sources` rotated by `shift` and multiplies them by `scale`.
 */
function radix4Gather(rows: usize, input: usize, sources: usize, n: i32, shift: i32, scale: f32, inverse: bool): void {
  const factor = f32x4.splat(scale)
  for (let b = 0; b < n; b += 4, sources += 16, rows += 32) {
    let s0 = load<i32>(sources) + shift
    let s1 = load<i32>(sources, 4) + shift
    let s2 = load<i32>(sources, 8) + shift
    let s3 = load<i32>(sources, 12) + shift
    if (s0 >= n) s0 -= n
    if (s1 >= n) s1 -= n
    if (s2 >= n) s2 -= n
    if (s3 >= n) s3 -= n
    const low = f32x4.mul(factor, v128.shuffle<i64>(v128.load64_zero(input + (<usize>s0 << 3)), v128.load64_zero(input + (<usize>s1 << 3)), 0, 2))
    const high = f32x4.mul(factor, v128.shuffle<i64>(v128.load64_zero(input + (<usize>s2 << 3)), v128.load64_zero(input + (<usize>s3 << 3)), 0, 2))
    const sums = f32x4.add(low, high)
    const differences = f32x4.sub(low, high)
    const e = quarter(differences)
    const ab = v128.shuffle<i64>(sums, differences, 0, 2)
    const ce = v128.shuffle<i64>(sums, inverse ? f32x4.neg(e) : e, 1, 3)
    v128.store(rows, f32x4.add(ab, ce))
    v128.store(rows, f32x4.sub(ab, ce), 16)
  }
}

/** Copy `bytes` bytes of complex numbers times `factor`. Short rows are copied faster by this loop than by `memory.copy`. */
// @ts-ignore: decorator
@inline
function move(target: usize, source: usize, bytes: usize, factor: v128): void {
  let v: usize = 0
  for (; v + 16 <= bytes; v += 16) v128.store(target + v, f32x4.mul(v128.load(source + v), factor))
  if (v < bytes) v128.store64_lane(target + v, f32x4.mul(v128.load64_zero(source + v), factor), 0)
}

/**
 * Pass of any radix `r` on `r` rows `span` apart, as a sum over all pairs of rows. `table` holds all twiddle
 * factors of length `n` and `rows` is scratch memory for `r` rows.
 */
function radixAny(p: usize, span: usize, width: usize, t: usize, along: bool, plain: bool, table: usize, r: i32, n: i32, rows: usize): void {
  move(rows, p, width, f32x4.splat(1))
  for (let q = 1; q < r; q++, t += 32) {
    for (let v: usize = 0, w = t; v < width; v += 16) {
      const x = v128.load(p + <usize>q * span + v)
      v128.store(rows + <usize>q * width + v, plain ? x : rotate(x, along ? v128.load(w) : v128.load64_splat(w), along ? v128.load(w, 16) : v128.load64_splat(w, 16)))
      if (along) w += <usize>(r - 1) << 5
    }
  }
  for (let s = 0; s < r; s++) {
    const target = p + <usize>s * span
    move(target, rows, width, f32x4.splat(1))
    for (let q = 1; q < r; q++) {
      const re = real(table, ((q * s) % r) * (n / r))
      const im = imaginary(table, ((q * s) % r) * (n / r))
      for (let v: usize = 0; v < width; v += 16) {
        v128.store(target + v, f32x4.add(v128.load(target + v), rotate(v128.load(rows + <usize>q * width + v), re, im)))
      }
    }
  }
}

// The passes as functions of their own, one for each layout, which keeps their loops small.

function radix2Along(p: usize, span: usize, t: usize): void {
  radix2(p, span, span, t, true, false)
}

function radix2Across(p: usize, span: usize, width: usize, t: usize, plain: bool): void {
  if (plain) radix2(p, span, width, t, false, true)
  else radix2(p, span, width, t, false, false)
}

function radix4Along(p: usize, span: usize, t: usize, inverse: bool): void {
  radix4(p, span, span, t, true, false, inverse)
}

function radix4Across(p: usize, span: usize, width: usize, t: usize, plain: bool, inverse: bool): void {
  if (plain) radix4(p, span, width, t, false, true, inverse)
  else radix4(p, span, width, t, false, false, inverse)
}

/**
 * The passes of the factors `first` down to `last` on `count` rows of `width` bytes from `rows`. `along` says
 * that a row is one element of a single line, whose first pass `radix4Gather` has done.
 */
function passes(job: usize, rows: usize, count: i32, first: i32, last: i32, width: usize, spare: usize, along: bool, inverse: bool): void {
  const n = arg(job, LENGTH)
  const table = <usize>arg(job, TWIDDLES)
  let t = <usize>arg(job, PASSES)
  let done = 1
  for (let f = arg(job, FACTORS) - 1; f >= last; f--) {
    const r = arg(job, FACTORS + 1 + f)
    const span = <usize>done * width
    // bytes of the table for two elements of a row
    const pair = <usize>(r - 1) << 5
    if (f <= first && !(along && done == 1)) {
      for (let b = 0; b < count; b += r * done) {
        const p = rows + <usize>b * width
        if (along) {
          if (r == 4) radix4Along(p, span, t, inverse)
          else if (r == 2) radix2Along(p, span, t)
          else radixAny(p, span, span, t, true, false, table, r, n, spare)
          continue
        }
        for (let k = 0; k < done; k++) {
          const q = p + <usize>k * width
          const tk = t + <usize>(k >> 1) * pair + (<usize>(k & 1) << 3)
          if (r == 4) radix4Across(q, span, width, tk, k == 0, inverse)
          else if (r == 2) radix2Across(q, span, width, tk, k == 0)
          else radixAny(q, span, width, tk, false, k == 0, table, r, n, spare)
        }
      }
    }
    t += <usize>((done + 1) >> 1) * pair
    done *= r
  }
}

/** All passes on `n` rows: the first ones piece by piece on as many rows as fit into `LOCAL` bytes, then the others on all rows. */
function transform(job: usize, rows: usize, n: i32, width: usize, spare: usize, along: bool, inverse: bool): void {
  const top = arg(job, FACTORS) - 1
  let piece = 1
  let split = top + 1
  while (split > 0 && <usize>(piece * arg(job, FACTORS + split)) * width <= LOCAL) piece *= arg(job, FACTORS + split--)
  if (split <= top) for (let b = 0; b < n; b += piece) passes(job, rows + <usize>b * width, piece, top, split, width, spare, along, inverse)
  if (split > 0) passes(job, rows, n, split - 1, 0, width, spare, along, inverse)
}

/**
 * Transform `LINES` lines of length `LENGTH` whose elements are `STRIDE` elements apart, from `INPUT` to `OUTPUT`.
 *
 * `TWIDDLES` holds `exp(-+2 pi i j / n)`, `PASSES` the twiddle factors in the order of each pass, and `ORDER` the
 * position of each input element in the mixed radix order of `FACTORS`, followed by the input element of each
 * position. Input and output are rotated by `SHIFT`, the output is multiplied by `SCALE`. With one column a line is transformed with vectors along it, which needs a
 * length that is a multiple of four.
 */
export function fft(job: usize, part: i32, parts: i32): void {
  const n = arg(job, LENGTH)
  const stride = <u32>arg(job, STRIDE)
  const lines = arg(job, LINES)
  const columns = arg(job, COLUMNS)
  const shift = arg(job, SHIFT)
  const inverse = arg(job, INVERSE) != 0
  const scale = load<f32>(job + (SCALE << 2))
  const along = columns == 1
  const order = <usize>arg(job, ORDER)
  const bases = <usize>arg(job, WORK) + THREAD * <usize>arg(job, WORK_BYTES)
  const rows = bases + 256
  const width = <usize>columns << 3
  const spare = rows + <usize>n * width
  const step = <usize>stride << 3
  const groups = (lines + columns - 1) / columns
  const end = partStart(groups, part + 1, parts)
  for (let g = partStart(groups, part, parts); g < end; g++) {
    if (along) {
      const line = (<usize>g * <usize>n) << 3
      const tail = <usize>(n - shift) << 3
      radix4Gather(rows, <usize>arg(job, INPUT) + line, order + (<usize>n << 2), n, shift, scale, inverse)
      transform(job, rows, n, width, spare, true, inverse)
      move(<usize>arg(job, OUTPUT) + line + (<usize>shift << 3), rows, tail, f32x4.splat(1))
      move(<usize>arg(job, OUTPUT) + line, rows + tail, <usize>shift << 3, f32x4.splat(1))
      continue
    }
    const count = min(columns, lines - g * columns)
    for (let c = 0; c < count; c++) {
      const line = <u32>(g * columns + c)
      store<usize>(bases + (<usize>c << 2), (<usize>(line / stride) * <usize>n * <usize>stride + <usize>(line % stride)) << 3)
    }
    if (count < columns) memory.fill(rows, 0, <usize>n * width)
    // lines that are neighbours in memory are copied as one piece
    const together = <u32>(g * columns) % stride + <u32>count <= stride
    const first = load<usize>(bases)
    if (together) {
      for (let s = 0; s < n; s++) {
        let j = s - shift
        if (j < 0) j += n
        move(rows + <usize>load<i32>(order + (<usize>j << 2)) * width, <usize>arg(job, INPUT) + <usize>s * step + first, <usize>count << 3, f32x4.splat(1))
      }
    } else {
      // line by line, as lines that are a power of two apart compete for the same places in the cache
      for (let c = 0; c < count; c++) {
        const source = <usize>arg(job, INPUT) + load<usize>(bases + (<usize>c << 2))
        const column = rows + (<usize>c << 3)
        for (let s = 0; s < n; s++) {
          let j = s - shift
          if (j < 0) j += n
          store<u64>(column + <usize>load<i32>(order + (<usize>j << 2)) * width, load<u64>(source + <usize>s * step))
        }
      }
    }
    transform(job, rows, n, width, spare, false, inverse)
    const factor = f32x4.splat(scale)
    if (together) {
      for (let k = 0; k < n; k++) {
        let j = k + shift
        if (j >= n) j -= n
        move(<usize>arg(job, OUTPUT) + <usize>j * step + first, rows + <usize>k * width, <usize>count << 3, factor)
      }
    } else {
      for (let v: usize = 0; v < <usize>n * width; v += 16) v128.store(rows + v, f32x4.mul(v128.load(rows + v), factor))
      for (let c = 0; c < count; c++) {
        const target = <usize>arg(job, OUTPUT) + load<usize>(bases + (<usize>c << 2))
        const column = rows + (<usize>c << 3)
        for (let k = 0; k < n; k++) {
          let j = k + shift
          if (j >= n) j -= n
          store<u64>(target + <usize>j * step, load<u64>(column + <usize>k * width))
        }
      }
    }
  }
}
