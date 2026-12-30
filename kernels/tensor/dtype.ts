/**
 * Element type of a tensor.
 *
 * `bool` is stored as one unsigned 32 bit integer per element (zero or one), `int32` and `float32` as such, and
 * `complex64` as a pair of `float32` (real, imaginary). There is no float64, int64 or complex128, as WebGPU has no 64
 * bit types: values that PyTorch would hold in double precision are single precision here.
 */
export type DType = 'bool' | 'int32' | 'float32' | 'complex64'

/** The dtypes by rank of promotion, lowest first. */
const ORDER: DType[] = ['bool', 'int32', 'float32', 'complex64']

/**
 * Common dtype of operands of the given dtypes: the highest of them in the order `bool < int32 < float32 < complex64`.
 *
 * @param dtypes - Dtypes of the operands, at least one.
 * @returns The dtype that all operands are converted to.
 */
export const promote = (...dtypes: DType[]): DType => ORDER[Math.max(...dtypes.map((d) => ORDER.indexOf(d)))]

/** Bytes of one stored element: 8 for `complex64`, 4 for all other dtypes, including `bool`. */
export const bytesOf = (dtype: DType): number => (dtype === 'complex64' ? 8 : 4)

/** WGSL type that stores an element of `dtype`: `u32`, `i32`, `f32` or `vec2<f32>`. */
export const wgslType = (dtype: DType): string =>
  ({ bool: 'u32', int32: 'i32', float32: 'f32', complex64: 'vec2<f32>' })[dtype]

/** Whether `dtype` is `complex64`. */
export const isComplex = (dtype: DType): boolean => dtype === 'complex64'
/** Whether `dtype` is `float32` or `complex64`, the dtypes that gradients are defined for. */
export const isFloating = (dtype: DType): boolean => dtype === 'float32' || dtype === 'complex64'

/** Dtype of the real part: `float32` for `complex64`, the dtype itself otherwise. */
export const toReal = (dtype: DType): DType => (dtype === 'complex64' ? 'float32' : dtype)

/**
 * A complex number on the JavaScript side, immutable.
 *
 * Used for scalar operands and for values read back from complex tensors. The parts are JavaScript numbers; they are
 * rounded to `float32` when they enter a kernel.
 */
export class Complex {
  /** Real part. */
  readonly re: number
  /** Imaginary part. */
  readonly im: number
  /**
   * @param re - Real part.
   * @param im - Imaginary part.
   */
  constructor(re: number, im = 0) {
    this.re = re
    this.im = im
  }
  /** Complex conjugate `re - i im`. */
  conj(): Complex {
    return new Complex(this.re, -this.im)
  }
  /** Magnitude `sqrt(re^2 + im^2)`. */
  abs(): number {
    return Math.hypot(this.re, this.im)
  }
  /** Product with a real or complex scalar. */
  mul(other: Scalar): Complex {
    const o = toComplex(other)
    return new Complex(this.re * o.re - this.im * o.im, this.re * o.im + this.im * o.re)
  }
  /** Sum with a real or complex scalar. */
  add(other: Scalar): Complex {
    const o = toComplex(other)
    return new Complex(this.re + o.re, this.im + o.im)
  }
}

/** A single value on the JavaScript side. As an operand it broadcasts like a tensor without dimensions. */
export type Scalar = number | boolean | Complex

/** Create the complex number `re + i im`. */
export const complex = (re: number, im = 0): Complex => new Complex(re, im)
/** `value` as a complex number. Booleans become zero or one. */
export const toComplex = (value: Scalar): Complex => (value instanceof Complex ? value : new Complex(Number(value)))

/**
 * Dtype a scalar operand takes part in type promotion with.
 *
 * A `Complex` is `complex64` and a boolean is `bool`. A number is `int32` if it is an integer with a magnitude below
 * `2^31` and `float32` otherwise, so `x.add(2)` keeps an integer `x` integer and `x.add(0.5)` makes it `float32`.
 * Infinities and NaN are `float32`.
 */
export const scalarDType = (value: Scalar): DType => {
  if (value instanceof Complex) return 'complex64'
  if (typeof value === 'boolean') return 'bool'
  if (Number.isInteger(value) && Math.abs(value) < 2 ** 31) return 'int32'
  return 'float32'
}

/**
 * WGSL converting the expression `x` of type `from` to type `to`.
 *
 * Conversion to `complex64` sets the imaginary part to zero, conversion from it keeps the real part only. Conversion to
 * `bool` tests for a non-zero value, for complex values that of the real part, and float to integer truncates towards
 * zero.
 *
 * @param x - WGSL expression of the stored type of `from`.
 * @param from - Dtype of `x`.
 * @param to - Dtype of the result.
 * @returns A WGSL expression of the stored type of `to`.
 */
export function wgslCast(x: string, from: DType, to: DType): string {
  if (from === to) return x
  if (to === 'complex64') return `vec2<f32>(${wgslCast(x, from, 'float32')}, 0.0)`
  if (from === 'complex64') return wgslCast(`${x}.x`, 'float32', to)
  if (to === 'bool') return `u32(${x} != ${from === 'float32' ? '0.0' : '0'})`
  return `${wgslType(to)}(${x})`
}
