/**
 * Kernels on strided operands: element-wise maps, indexed reads and sums, and reductions.
 *
 * Arguments of a job, as integers of its record: the kernel `OP`, the number of inputs `NIN`, `RANK`, the number
 * `COUNT` of elements and `SHAPE` of the result, then one slot per input and one for the result with its pointer,
 * flags and the steps in bytes along each dimension. The flags hold the stored dtype, the dtype the kernel wants,
 * whether the operand is a constant in `CELLS`, and the kernel that casts one to the other.
 */
import { mapInner } from './generated'
import { BLOCK, SCRATCH, arg, partStart, scratch } from './runtime'

const OP = 8
const NIN = 9
/** Position of the rank of the result in the arguments of a job. */
export const RANK = 10
/** Position of the number of elements of the result. */
export const COUNT = 11
/** Position of the first size of the shape of the result. */
export const SHAPE = 12
const SLOT = 24
const SLOT_INTS = 16
const CELLS = 104
/** Position of the first parameter of the kernel, after the slots and the constants. */
export const PARAMS = 120
const CONSTANT = 16

/** Pointer and step of the operand that `operand` has prepared. */
let PTR: usize = 0
let STEP: usize = 0

/** Bytes of an element of the dtype with number `dtype`: bool, int32, float32, complex64. */
// @ts-ignore: decorator
@inline
function width(dtype: i32): usize {
  return dtype == 3 ? 8 : 4
}

/** Address of slot `k` in the record of the job. */
// @ts-ignore: decorator
@inline
function slot(job: usize, k: i32): usize {
  return job + (<usize>(SLOT + SLOT_INTS * k) << 2)
}

/** Step in bytes of slot `k` along dimension `d`, zero for a negative `d`. */
// @ts-ignore: decorator
@inline
export function step(job: usize, k: i32, d: i32): usize {
  return d < 0 ? <usize>0 : <usize>load<i32>(slot(job, k) + 8 + (<usize>d << 2))
}

/** Pointer of slot `k` that `seek` has set. */
// @ts-ignore: decorator
@inline
export function pointer(k: i32): usize {
  return load<usize>(SCRATCH + 80 + (<usize>k << 2))
}

/** Move the pointers of the first `slots` slots to index `row` of the dimensions `[first, first + dims)`, from `from` or their start. */
export function seek(job: usize, slots: i32, row: u32, first: i32, dims: i32, restart: bool): void {
  if (restart) for (let k = 0; k < slots; k++) store<usize>(SCRATCH + 80 + (<usize>k << 2), load<usize>(slot(job, k)))
  for (let d = first + dims - 1; d >= first; d--) {
    const n = <u32>arg(job, SHAPE + d)
    const c = row % n
    row /= n
    if (c) for (let k = 0; k < slots; k++) store<usize>(SCRATCH + 80 + (<usize>k << 2), pointer(k) + <usize>c * step(job, k, d))
  }
}

/**
 * Prepare `n` elements of input `k` from `p` with step `s` for a kernel: cast to the dtype it wants, and a
 * constant repeated to 16 bytes. Sets `PTR` and `STEP`.
 */
function operand(job: usize, k: i32, p: usize, s: usize, n: i32): void {
  const flags = load<i32>(slot(job, k), 4)
  const type = (flags >> 2) & 3
  const cell = SCRATCH + (<usize>k << 4)
  PTR = p
  STEP = s
  if (flags & CONSTANT) {
    PTR = job + (<usize>(CELLS + 4 * k) << 2)
    STEP = 0
    return
  }
  if ((flags & 3) != type) {
    PTR = s ? scratch(k) : cell
    STEP = s ? width(type) : 0
    mapInner(flags >> 8, p, 0, 0, PTR, s ? n : 1, s, 0, 0, STEP)
  } else if (s == 0) {
    if (type == 3) store<u64>(cell, load<u64>(p))
    else store<u32>(cell, load<u32>(p))
    PTR = cell
  }
  if (STEP) return
  if (type == 3) store<u64>(cell, load<u64>(cell), 8)
  else v128.store(cell, i32x4.splat(load<i32>(cell)))
}

/** Element-wise kernel `OP` of the inputs, written to the last slot. */
export function strided(job: usize, part: i32, parts: i32): void {
  const nin = arg(job, NIN)
  const last = arg(job, RANK) - 1
  const length: u32 = last < 0 ? 1 : arg(job, SHAPE + last)
  const end = <u32>partStart(arg(job, COUNT), part + 1, parts)
  for (let i = <u32>partStart(arg(job, COUNT), part, parts); i < end; ) {
    const row = i / length
    let column = i - row * length
    seek(job, nin + 1, row, 0, last, true)
    const stop = column + min(end - i, length - column)
    i += stop - column
    const so = step(job, nin, last)
    for (; column < stop; column += BLOCK) {
      const n = <i32>min(stop - column, <u32>BLOCK)
      let pa: usize = 0, pb: usize = 0, pc: usize = 0, sa: usize = 0, sb: usize = 0, sc: usize = 0
      if (nin > 2) {
        const s = step(job, 2, last)
        operand(job, 2, pointer(2) + <usize>column * s, s, n)
        pc = PTR
        sc = STEP
      }
      if (nin > 1) {
        const s = step(job, 1, last)
        operand(job, 1, pointer(1) + <usize>column * s, s, n)
        pb = PTR
        sb = STEP
      }
      if (nin > 0) {
        const s = step(job, 0, last)
        operand(job, 0, pointer(0) + <usize>column * s, s, n)
        pa = PTR
        sa = STEP
      }
      mapInner(arg(job, OP), pa, pb, pc, pointer(nin) + <usize>column * so, n, sa, sb, sc, so)
    }
  }
}

/** Zero `PARAMS[1]` bytes from `PARAMS[0]`. */
export function fill(job: usize, part: i32, parts: i32): void {
  const bytes = <usize>arg(job, PARAMS + 1)
  const lines = <i32>((bytes + 63) >> 6)
  const start = <usize>partStart(lines, part, parts) << 6
  memory.fill(<usize>arg(job, PARAMS) + start, 0, min(bytes, <usize>partStart(lines, part + 1, parts) << 6) - start)
}

/**
 * Elements of the first slot at the indices of the second along one dimension. `PARAMS` holds the step in bytes
 * and the size of that dimension.
 */
export function take(job: usize, part: i32, parts: i32): void {
  const last = arg(job, RANK) - 1
  const length: u32 = last < 0 ? 1 : arg(job, SHAPE + last)
  const along = <usize>arg(job, PARAMS)
  const size = arg(job, PARAMS + 1)
  const wide = (load<i32>(slot(job, 0), 4) & 3) == 3
  const end = <u32>partStart(arg(job, COUNT), part + 1, parts)
  for (let i = <u32>partStart(arg(job, COUNT), part, parts); i < end; ) {
    const row = i / length
    const column = i - row * length
    seek(job, 3, row, 0, last, true)
    const n = min(end - i, length - column)
    i += n
    const sx = step(job, 0, last)
    const sj = step(job, 1, last)
    let px = pointer(0) + <usize>column * sx
    let pj = pointer(1) + <usize>column * sj
    let po = pointer(2) + (<usize>column << (wide ? 3 : 2))
    for (let c: u32 = 0; c < n; c++) {
      let j = load<i32>(pj)
      if (j < 0) j += size
      const source = px + <usize>j * along
      if (wide) store<u64>(po, load<u64>(source))
      else store<u32>(po, load<u32>(source))
      px += sx
      pj += sj
      po += wide ? 8 : 4
    }
  }
}

/**
 * Sums of the elements of the first slot that share a target along one dimension. The sources of target `t` are
 * `order[start[t]], ..., order[start[t + 1] - 1]`. `PARAMS` holds the step of the sources in bytes, the number of
 * elements of a slice, the number of targets, and the pointers of `order` and `start`.
 */
export function indexAdd(job: usize, part: i32, parts: i32): void {
  const last = arg(job, RANK) - 1
  const length: u32 = last < 0 ? 1 : arg(job, SHAPE + last)
  const along = <usize>arg(job, PARAMS)
  const inner = <u32>arg(job, PARAMS + 1)
  const size = <u32>arg(job, PARAMS + 2)
  const order = <usize>arg(job, PARAMS + 3)
  const start = <usize>arg(job, PARAMS + 4)
  const dtype = load<i32>(slot(job, 0), 4) & 3
  const end = <u32>partStart(arg(job, COUNT), part + 1, parts)
  for (let i = <u32>partStart(arg(job, COUNT), part, parts); i < end; ) {
    const row = i / length
    const column = i - row * length
    seek(job, 2, row, 0, last, true)
    const n = min(end - i, length - column)
    const sx = step(job, 0, last)
    let px = pointer(0) + <usize>column * sx
    let po = pointer(1) + <usize>column * width(dtype)
    for (let c: u32 = 0; c < n; c++) {
      const target = start + (<usize>(((i + c) / inner) % size) << 2)
      let re: f32 = 0, im: f32 = 0, int: i32 = 0
      for (let q = load<i32>(target); q < load<i32>(target, 4); q++) {
        const source = px + <usize>load<i32>(order + (<usize>q << 2)) * along
        if (dtype < 2) int += load<i32>(source)
        else re += load<f32>(source)
        if (dtype == 3) im += load<f32>(source, 4)
      }
      if (dtype < 2) store<i32>(po, int)
      else store<f32>(po, re)
      if (dtype == 3) store<f32>(po, im, 4)
      px += sx
      po += width(dtype)
    }
    i += n
  }
}

const OUTER = PARAMS
const REDUCTION = PARAMS + 2
const DTYPE = PARAMS + 3
const MULTIPLY = PARAMS + 4
const COPY = PARAMS + 5
const COMBINE = PARAMS + 6
const PIECES = PARAMS + 7
const SUM = 0
const PROD = 1
const MAX = 2
const MIN = 3
const ARGMAX = 4

/** Keep the pointers that `seek` has set, or set them to the kept ones. */
// @ts-ignore: decorator
@inline
function keep(restore: bool): void {
  memory.copy(SCRATCH + (restore ? 80 : 104), SCRATCH + (restore ? 104 : 80), 20)
}

/** Product of `n` elements of all inputs from `column` of dimension `d`, in the dtype of the reduction. Sets `PTR` and `STEP`. */
function product(job: usize, d: i32, column: u32, n: i32): void {
  const s = step(job, 0, d)
  operand(job, 0, pointer(0) + <usize>column * s, s, n)
  const size = width(arg(job, DTYPE))
  for (let k = 1; k < arg(job, NIN); k++) {
    const p = PTR
    const ps = STEP
    const sk = step(job, k, d)
    operand(job, k, pointer(k) + <usize>column * sk, sk, n)
    mapInner(arg(job, MULTIPLY), p, PTR, 0, scratch(4), n, ps, STEP, 0, size)
    PTR = scratch(4)
    STEP = size
  }
}

/**
 * Reduction over the dimensions after the first `OUTER` ones by rows of the result: each block of a row is the
 * combination of the products of the inputs over all reduced indices. The result is contiguous.
 */
export function reduceRows(job: usize, part: i32, parts: i32): void {
  const nin = arg(job, NIN)
  const rank = arg(job, RANK)
  const last = arg(job, OUTER) - 1
  const length = <u32>arg(job, SHAPE + last)
  const size = width(arg(job, DTYPE))
  let combinations: u32 = 1
  for (let d = last + 1; d < rank; d++) combinations *= <u32>arg(job, SHAPE + d)
  const end = <u32>partStart(arg(job, COUNT), part + 1, parts)
  for (let i = <u32>partStart(arg(job, COUNT), part, parts); i < end; ) {
    const row = i / length
    let column = i - row * length
    seek(job, nin + 1, row, 0, last, true)
    keep(false)
    const stop = column + min(end - i, length - column)
    i += stop - column
    for (; column < stop; column += BLOCK) {
      const n = <i32>min(stop - column, <u32>BLOCK)
      for (let r: u32 = 0; r < combinations; r++) {
        keep(true)
        seek(job, nin, r, last + 1, rank - last - 1, false)
        product(job, last, column, n)
        const po = pointer(nin) + <usize>column * size
        if (r == 0) mapInner(arg(job, COPY), PTR, 0, 0, po, n, STEP, 0, 0, size)
        else mapInner(arg(job, COMBINE), po, PTR, 0, po, n, size, STEP, 0, size)
      }
    }
  }
}

let ACC: f64 = 0
let ACC_IM: f64 = 0
let ACC_INT: i32 = 0
let BEST: i32 = 0

/** Combine `n` elements from `p` with the accumulators. `first` is the index of the first element for `argmax` and `argmin`. */
function reduceBlock(reduction: i32, dtype: i32, p: usize, s: usize, n: i32, first: i32): void {
  if (dtype == 3) {
    if (reduction == SUM) {
      let sum = f32x4.splat(0)
      if (s == 8) for (; n >= 2; n -= 2, p += 16) sum = f32x4.add(sum, v128.load(p))
      ACC += <f64>f32x4.extract_lane(sum, 0) + <f64>f32x4.extract_lane(sum, 2)
      ACC_IM += <f64>f32x4.extract_lane(sum, 1) + <f64>f32x4.extract_lane(sum, 3)
      for (; n > 0; n--, p += s) {
        ACC += load<f32>(p)
        ACC_IM += load<f32>(p, 4)
      }
      return
    }
    for (; n > 0; n--, p += s) {
      const re = ACC * load<f32>(p) - ACC_IM * load<f32>(p, 4)
      ACC_IM = ACC * load<f32>(p, 4) + ACC_IM * load<f32>(p)
      ACC = re
    }
    return
  }
  if (dtype == 2 && reduction == SUM) {
    let sum = f32x4.splat(0)
    let other = f32x4.splat(0)
    if (s == 4) {
      for (; n >= 8; n -= 8, p += 32) {
        sum = f32x4.add(sum, v128.load(p))
        other = f32x4.add(other, v128.load(p, 16))
      }
    }
    sum = f32x4.add(sum, other)
    ACC += <f64>f32x4.extract_lane(sum, 0) + <f64>f32x4.extract_lane(sum, 1) + <f64>f32x4.extract_lane(sum, 2) + <f64>f32x4.extract_lane(sum, 3)
    for (; n > 0; n--, p += s) ACC += load<f32>(p)
    return
  }
  const greatest = reduction == MAX || reduction == ARGMAX
  if (dtype == 2 && (reduction == MAX || reduction == MIN) && s == 4 && n >= 4) {
    let best = v128.load(p)
    // `max` and `min` return a NaN, as PyTorch does
    for (n -= 4, p += 16; n >= 4; n -= 4, p += 16) best = greatest ? f32x4.max(best, v128.load(p)) : f32x4.min(best, v128.load(p))
    const pair = greatest ? f32x4.max(best, v128.shuffle<f32>(best, best, 2, 3, 0, 1)) : f32x4.min(best, v128.shuffle<f32>(best, best, 2, 3, 0, 1))
    const one = greatest ? max(f32x4.extract_lane(pair, 0), f32x4.extract_lane(pair, 1)) : min(f32x4.extract_lane(pair, 0), f32x4.extract_lane(pair, 1))
    ACC = greatest ? max(ACC, <f64>one) : min(ACC, <f64>one)
  }
  for (let q = first; n > 0; n--, p += s, q++) {
    if (dtype == 2) {
      const v = <f64>load<f32>(p)
      if (reduction == PROD) ACC *= v
      else if (reduction == MAX) ACC = max(ACC, v)
      else if (reduction == MIN) ACC = min(ACC, v)
      else if ((greatest ? v > ACC : v < ACC) || (v != v && ACC == ACC) || q == 0) {
        ACC = v
        BEST = q
      }
    } else {
      const v = load<i32>(p)
      if (reduction == SUM) ACC_INT += v
      else if (reduction == PROD) ACC_INT *= v
      else if ((greatest ? v > ACC_INT : v < ACC_INT) || (q == 0 && reduction >= ARGMAX)) {
        ACC_INT = v
        BEST = q
      }
    }
  }
}

/**
 * Reduction over the dimensions after the first `OUTER` ones by elements of the result: the products of the
 * inputs along the last dimension are combined block by block. Sums of floats are accumulated in double precision.
 *
 * With `PIECES` the result is a single element and the job computes that many partial results, each over a part
 * of the blocks, for a second job to reduce.
 */
export function reduceElements(job: usize, part: i32, parts: i32): void {
  const nin = arg(job, NIN)
  const last = arg(job, RANK) - 1
  const outer = arg(job, OUTER)
  const length = <u32>arg(job, SHAPE + last)
  const reduction = arg(job, REDUCTION)
  const dtype = arg(job, DTYPE)
  const pieces = <u32>arg(job, PIECES)
  const greatest = reduction == MAX || reduction == ARGMAX
  const blocks = (length + <u32>BLOCK - 1) / <u32>BLOCK
  let units = blocks
  for (let d = outer; d < last; d++) units *= <u32>arg(job, SHAPE + d)
  const end = <u32>partStart(arg(job, COUNT), part + 1, parts)
  for (let i = <u32>partStart(arg(job, COUNT), part, parts); i < end; i++) {
    seek(job, nin + 1, pieces ? 0 : i, 0, outer, true)
    keep(false)
    ACC = reduction == SUM ? 0 : reduction == PROD ? 1 : greatest ? -Infinity : Infinity
    ACC_IM = 0
    // of bool, `max` is `any` and `min` is `all`
    ACC_INT = reduction == SUM ? 0 : reduction == PROD ? 1 : greatest ? (dtype == 0 ? 0 : i32.MIN_VALUE) : dtype == 0 ? 1 : i32.MAX_VALUE
    BEST = 0
    const from = pieces ? <u32>((<u64>units * <u64>i) / <u64>pieces) : 0
    const to = pieces ? <u32>((<u64>units * <u64>(i + 1)) / <u64>pieces) : units
    for (let u = from; u < to; u++) {
      const r = u / blocks
      const column = (u - r * blocks) * <u32>BLOCK
      if (u == from || column == 0) {
        keep(true)
        seek(job, nin, r, outer, last - outer, false)
      }
      const n = <i32>min(length - column, <u32>BLOCK)
      product(job, last, column, n)
      reduceBlock(reduction, dtype, PTR, STEP, n, <i32>(r * length + column))
    }
    const po = pointer(nin) + (pieces ? <usize>i * width(dtype) : 0)
    if (reduction >= ARGMAX) store<i32>(po, BEST)
    else if (dtype < 2) store<i32>(po, ACC_INT)
    else store<f32>(po, <f32>ACC)
    if (dtype == 3) store<f32>(po, <f32>ACC_IM, 4)
  }
}
