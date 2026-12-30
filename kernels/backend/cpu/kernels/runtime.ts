/**
 * Helpers of all kernels: the job record, the scratch memory of a thread and complex arithmetic on vectors.
 *
 * A job is a record of `JOB_INTS` 32 bit integers in the shared memory, written by `../queue.ts`. Its first
 * eight integers belong to the queue, the others are the arguments of the kernel. A kernel runs as `parts`
 * calls, possibly on different threads, that must not write the same memory.
 */

/** Start of the scratch memory of this thread: 16 bytes per operand for values that are constant along a block, then `BLOCK` elements per operand. */
export let SCRATCH: usize = 0
/** Elements of a block of the scratch memory, the number of elements that the strided kernels handle at a time. */
export const BLOCK: i32 = 1024
/** Bytes at the start of the scratch memory before its blocks. */
export const SCRATCH_BLOCKS: usize = 128

/** Number of this thread among the threads of the pool, which indexes the work memory that a job has per thread. */
export let THREAD: usize = 0

/**
 * Set the scratch memory and the number of the thread that this instance of the module runs on. Called once per thread
 * before any kernel.
 */
export function setScratch(pointer: usize, thread: usize): void {
  SCRATCH = pointer
  THREAD = thread
}

/** Integer `k` of the record of the job at `job`. */
// @ts-ignore: decorator
@inline
export function arg(job: usize, k: i32): i32 {
  return load<i32>(job + (<usize>k << 2))
}

/** First element of part `part` of `parts` equal parts of `count` elements. */
// @ts-ignore: decorator
@inline
export function partStart(count: i32, part: i32, parts: i32): i32 {
  return <i32>((<u64>count * <u64>part) / <u64>parts)
}

/** Block `k` of the scratch memory. */
// @ts-ignore: decorator
@inline
export function scratch(k: i32): usize {
  return SCRATCH + SCRATCH_BLOCKS + <usize>k * (<usize>BLOCK << 3)
}

/** Memory of this thread for the arrays and structs of the translated kernels. */
// @ts-ignore: decorator
@inline
export function frames(): usize {
  return scratch(6)
}

/** Vector with `x` and `y` in its first two lanes, the `vec2<f32>` of WGSL. */
// @ts-ignore: decorator
@inline
export function vec2(x: f32, y: f32): v128 {
  return f32x4.replace_lane(f32x4.splat(x), 1, y)
}

/** Vector with `x`, `y` and `z` in its first three lanes, the `vec3<f32>` of WGSL. */
// @ts-ignore: decorator
@inline
export function vec3(x: f32, y: f32, z: f32): v128 {
  return f32x4.replace_lane(vec2(x, y), 2, z)
}

/** Dot product of the first two lanes of `a` and `b`. */
// @ts-ignore: decorator
@inline
export function dot2(a: v128, b: v128): f32 {
  const products = f32x4.mul(a, b)
  return f32x4.extract_lane(products, 0) + f32x4.extract_lane(products, 1)
}

/** Euclidean length of the first two lanes of `a`, the magnitude of a complex number. */
// @ts-ignore: decorator
@inline
export function length2(a: v128): f32 {
  return sqrt<f32>(dot2(a, a))
}

/** Sign of a float as -1, 0 or 1, the `sign` of WGSL. NaN gives 0. */
export function sign_f32(x: f32): f32 {
  return f32(i32(x > 0)) - f32(i32(x < 0))
}

/** Sign of an integer as -1, 0 or 1, the `sign` of WGSL. */
export function sign_i32(x: i32): i32 {
  return i32(x > 0) - i32(x < 0)
}

/** `a * b` for two complex numbers per vector. */
// @ts-ignore: decorator
@inline
export function vcmul(a: v128, b: v128): v128 {
  const swapped = v128.shuffle<f32>(a, a, 1, 0, 3, 2)
  const re = v128.shuffle<f32>(b, b, 0, 0, 2, 2)
  const im = v128.xor(v128.shuffle<f32>(b, b, 1, 1, 3, 3), i32x4(0x80000000, 0, 0x80000000, 0))
  return f32x4.add(f32x4.mul(a, re), f32x4.mul(swapped, im))
}

/** Complex conjugate of two complex numbers per vector. */
// @ts-ignore: decorator
@inline
export function vcconj(a: v128): v128 {
  return v128.xor(a, i32x4(0, 0x80000000, 0, 0x80000000))
}

/** `a / b` for two complex numbers per vector. */
// @ts-ignore: decorator
@inline
export function vcdiv(a: v128, b: v128): v128 {
  // scaled by the larger part of b, as its square may leave the range of f32
  const magnitude = f32x4.abs(b)
  const scale = f32x4.max(magnitude, v128.shuffle<f32>(magnitude, magnitude, 1, 0, 3, 2))
  const c = f32x4.div(b, scale)
  const squares = f32x4.mul(c, c)
  return f32x4.div(vcmul(a, vcconj(c)), f32x4.mul(scale, f32x4.add(squares, v128.shuffle<f32>(squares, squares, 1, 0, 3, 2))))
}
