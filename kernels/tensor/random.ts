/** Seeded random tensors. */
import type { DType } from './dtype.ts'
import { Tensor, sizeOf, tensor } from './tensor.ts'
import type { Shape } from './tensor.ts'

/**
 * Random number generator (xoshiro128**) with a reproducible stream.
 *
 * The numbers are drawn on the host and uploaded. The stream differs from that of `torch.Generator`, so results with
 * the same seed do not agree with the Python package.
 */
export class Generator {
  /** The four words of the state. */
  private state: Uint32Array

  /**
   * @param seed - Seed of the stream, used as an unsigned 32 bit integer. The same seed gives the same numbers.
   */
  constructor(seed = 0) {
    let z = seed >>> 0
    this.state = Uint32Array.from({ length: 4 }, () => {
      z = (z + 0x9e3779b9) >>> 0
      let t = z ^ (z >>> 16)
      t = Math.imul(t, 0x21f0aaad)
      t ^= t >>> 15
      t = Math.imul(t, 0x735a2d97)
      return (t ^ (t >>> 15)) >>> 0
    })
  }

  /** The next number of the stream, uniform in [0, 1) with 32 random bits. */
  next(): number {
    const s = this.state
    const result = Math.imul(((Math.imul(s[1], 5) << 7) | (Math.imul(s[1], 5) >>> 25)) >>> 0, 9) >>> 0
    const t = s[1] << 9
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = (s[3] << 11) | (s[3] >>> 21)
    return result / 4294967296
  }

  /** The next standard normal number, by the Box-Muller transform of two uniform numbers. */
  normal(): number {
    return Math.sqrt(-2 * Math.log(1 - this.next())) * Math.cos(2 * Math.PI * this.next())
  }

  /** Tensor of `shape` filled with numbers from `sample`, two per complex element. */
  private fill(shape: Shape, dtype: DType, sample: () => number): Tensor {
    const n = sizeOf(shape) * (dtype === 'complex64' ? 2 : 1)
    return tensor(Float32Array.from({ length: n }, sample), { shape, dtype })
  }

  /**
   * Tensor of uniform values in `[low, high)`, as `torch.rand`. Complex tensors have independent uniform real and
   * imaginary parts.
   *
   * @param shape - Shape of the tensor.
   * @param dtype - Element type.
   * @param low - Lower bound, included.
   * @param high - Upper bound, excluded.
   */
  rand(shape: Shape, dtype: DType = 'float32', low = 0, high = 1): Tensor {
    return this.fill(shape, dtype, () => low + (high - low) * this.next())
  }

  /**
   * Tensor of standard normal values, as `torch.randn`. Complex tensors have unit variance, split evenly between real
   * and imaginary part.
   *
   * @param shape - Shape of the tensor.
   * @param dtype - Element type.
   */
  randn(shape: Shape, dtype: DType = 'float32'): Tensor {
    const scale = dtype === 'complex64' ? Math.SQRT1_2 : 1
    return this.fill(shape, dtype, () => scale * this.normal())
  }

  /**
   * Tensor of uniform integers in `[low, high)`, as `int32`.
   *
   * @param shape - Shape of the tensor.
   * @param low - Lowest value.
   * @param high - One above the highest value.
   */
  randint(shape: Shape, low: number, high: number): Tensor {
    return tensor(Int32Array.from({ length: sizeOf(shape) }, () => Math.floor(low + (high - low) * this.next())), { shape })
  }

  /** A random permutation of `0, ..., n - 1` on the host, by a Fisher-Yates shuffle. */
  permutation(n: number): Int32Array {
    const out = Int32Array.from({ length: n }, (_, i) => i)
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(this.next() * (i + 1))
      ;[out[i], out[j]] = [out[j], out[i]]
    }
    return out
  }
}
