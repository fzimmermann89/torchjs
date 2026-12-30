/** Gridding of the non-uniform Fourier transform on the CPU backend: arguments of `kernels/nufft.ts`. */
import { asFloats, asInts } from './memory.ts'
import type { Block } from './memory.ts'
import { open, submit } from './queue.ts'
import { upload, zero } from './kernels.ts'
import type { Handler } from './kernels.ts'

/** Coefficients of the polynomials of the weights by width and shape of the kernel. They live as long as the backend. */
export const polynomials = new Map<string, { block: Block; degree: number }>()

/**
 * Polynomials for the weights of the `width` grid points of a sample in its position `x` in `[-1, 1)` between two
 * grid points, as 16 coefficients per power: the weights are `exp(beta * (sqrt(1 - z^2) - 1))` with the distance
 * `z` in units of half the width. Chebyshev interpolation reaches float32 precision but for the root at the edge
 * of the kernel, where the weights are about `exp(-beta)`; wider kernels than that allows are evaluated directly.
 */
function polynomial(width: number, beta: number): { block?: Block; degree: number } {
  if (Math.exp(-beta) > 1e-6) return { degree: 0 }
  const key = `${width}:${beta}`
  let cached = polynomials.get(key)
  if (!cached) {
    const degree = width + 2
    const table = new Float32Array((degree + 1) * 16)
    const nodes = Array.from({ length: degree + 1 }, (_, i) => Math.cos((Math.PI * (i + 0.5)) / (degree + 1)))
    // coefficients of the Chebyshev polynomials
    const chebyshev = [[1], [0, 1]]
    for (let k = 2; k <= degree; k++) chebyshev.push(Array.from({ length: k + 1 }, (_, j) => 2 * (chebyshev[k - 1][j - 1] ?? 0) - (chebyshev[k - 2][j] ?? 0)))
    for (let o = 0; o < width; o++) {
      const values = nodes.map((x) => {
        const z = ((x + 1) / 2 + o) / (width / 2) - 1
        return Math.exp(beta * (Math.sqrt(Math.max(0, 1 - z * z)) - 1))
      })
      const coefficients = new Float64Array(degree + 1)
      for (let k = 0; k <= degree; k++) {
        const c = ((k ? 2 : 1) / (degree + 1)) * values.reduce((sum, v, i) => sum + v * Math.cos((Math.PI * k * (i + 0.5)) / (degree + 1)), 0)
        chebyshev[k].forEach((t, j) => (coefficients[j] += c * t))
      }
      coefficients.forEach((c, j) => (table[16 * j + o] = c))
    }
    cached = { block: upload(table), degree }
    polynomials.set(key, cached)
  }
  return cached
}

/**
 * `nufft:interpolate:rank,width,beta` and `nufft:spread:rank,width,beta` with the buffers and the meta buffer of
 * the WebGPU kernels: the number of samples, of joint images and of grid points, the size of the grid and the
 * number of separate transforms.
 *
 * Spreading zeroes the grids and then runs one job for the even and one for the odd slabs of the first dimension
 * of the grid.
 */
export const nufft: Handler = (key, meta, blocks: Block[]) => {
  const [, kind, parameters] = key.split(':')
  const [rank, width, beta] = parameters.split(',').map(Number)
  const adjoint = kind === 'spread'
  const [samples, joint, points] = meta.subarray(2, 5)
  const size = [1, 1, 1, ...meta.subarray(5, 5 + rank)].slice(-3)
  const [data, positions, table, target] = blocks
  const { block, degree } = polynomial(width, beta)
  const separate = meta[5 + rank]
  // an even number of slabs that are at least `width` thick
  const slabs = 2 * Math.max(1, Math.floor(meta[5] / (2 * width)))
  const group = joint
  if (adjoint) {
    zero(target, separate * joint * points * 8)
  }
  for (let phase = 0; phase < (adjoint ? 2 : 1); phase++) {
    const at = open('gridding')
    const [grids, values] = adjoint ? [target, data] : [data, target]
    asInts().set([grids.pointer, positions.pointer, values.pointer, table.pointer, samples, joint, separate, rank, width, 0, ...size, Number(adjoint), phase, slabs, group, degree, block?.pointer ?? 0], at + 8)
    asFloats()[at + 17] = beta
    submit(at)
  }
}
