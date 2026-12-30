/** Fourier transform along one dimension on the CPU backend: tables and arguments of `kernels/fft.ts`. */
import { upload } from './kernels.ts'
import type { Handler } from './kernels.ts'
import { acquire, asFloats, asInts, release } from './memory.ts'
import type { Block } from './memory.ts'
import { open, submit } from './queue.ts'

/** Twiddle factors and positions of the input elements by length and direction. They live as long as the backend. */
export const tables = new Map<string, { block: Block; factors: number[]; passes: number }>()

/** Lines along the last dimension that are transformed side by side if their length is not a multiple of four. */
const COLUMNS = 16

/** Factors of `n`, which has no prime factor above 13: the odd ones, then a two and fours. The passes run from the last to the first. */
function factorsOf(n: number): number[] {
  const factors: number[] = []
  let rest = n
  for (const p of [3, 5, 7, 11, 13]) for (; rest % p === 0; rest /= p) factors.push(p)
  const bits = Math.log2(rest)
  return [...factors, ...(bits % 2 ? [2] : []), ...new Array<number>(bits >> 1).fill(4)]
}

/** Position of element `i` in the order of a decimation in time with `factors`. */
const position = (i: number, n: number, factors: number[]): number =>
  factors.length ? (i % factors[0]) * (n / factors[0]) + position(Math.floor(i / factors[0]), n / factors[0], factors.slice(1)) : 0

/**
 * The tables of length `n`: all twiddle factors, the position of each input element and its inverse, and for each
 * pass, each two elements `k` of a row and each power `q` of the twiddle factor `(re, re)` and `(-im, im)` of both.
 */
function table(n: number, inverse: boolean): { block: Block; factors: number[]; passes: number } {
  const key = `${n}:${inverse}`
  let cached = tables.get(key)
  if (!cached) {
    const factors = factorsOf(n)
    const twiddle = (j: number): [number, number] => [Math.cos((2 * Math.PI * j) / n), (inverse ? 1 : -1) * Math.sin((2 * Math.PI * j) / n)]
    const passes: number[] = []
    let done = 1
    for (const r of factors.toReversed()) {
      for (let k = 0; k < done; k += 2) {
        for (let q = 1; q < r; q++) {
          const [[re0, im0], [re1, im1]] = [k, k + 1].map((element) => twiddle((q * element * (n / (r * done))) % n))
          passes.push(re0, re0, re1, re1, -im0, im0, -im1, im1)
        }
      }
      done *= r
    }
    const data = new Float32Array(4 * n + passes.length)
    const order = new Int32Array(data.buffer, 8 * n, 2 * n)
    for (let j = 0; j < n; j++) {
      data.set(twiddle(j), 2 * j)
      order[j] = position(j, n, factors)
      order[n + order[j]] = j
    }
    data.set(passes, 4 * n)
    cached = { block: upload(data), factors, passes: 16 * n }
    tables.set(key, cached)
  }
  return cached
}

/**
 * `fft`: transform of the contiguous complex tensor in `blocks[0]` to `blocks[1]`. The meta buffer holds from
 * index 2 on the length, the number of elements between those of a line, the number of lines, the offset of the
 * input, the rotation of input and output, whether the transform is the inverse, and the scale as a float.
 */
export const fft: Handler = (_key, meta, blocks) => {
  const [n, stride, lines, offset, shift, inverse] = meta.subarray(2, 8)
  const { block, factors, passes } = table(n, inverse !== 0)
  // lines that are neighbours in memory are transformed side by side, up to 256 kB of work
  let columns = Math.max(4, Math.min(64, stride & ~1, 2 ** Math.floor(Math.log2(32768 / n))))
  if (stride === 1) columns = n % 4 ? COLUMNS : 1
  const bytes = 256 + (n * columns + Math.max(n, Math.max(...factors) * columns)) * 8
  const work = acquire(bytes)
  const at = open('fft')
  asInts().set([blocks[0].pointer + 8 * offset, blocks[1].pointer, n, stride, lines, columns, shift, inverse, 0, block.pointer, block.pointer + 8 * n, work.pointer, bytes, block.pointer + passes, factors.length, ...factors], at + 8)
  asFloats()[at + 16] = new Float32Array(meta.buffer, meta.byteOffset, meta.length)[8]
  submit(at)
  release(work)
}
