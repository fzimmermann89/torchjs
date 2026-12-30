/** Fast Fourier transforms of any length along any dimensions. */
import { backend, kernelHead, perDevice, run } from '../backend/device.ts'
import { PRELUDE, cast, contiguous, mul } from './map.ts'
import { Tensor, keep, noGrad, record, tensor, tidy } from './tensor.ts'
import { moveaxis, narrow, normalizeDims, pad } from './views.ts'

/** Which direction is scaled by `1/n`: the inverse (`backward`), the forward, or both by `1/sqrt(n)` (`ortho`). */
export type FFTNorm = 'backward' | 'ortho' | 'forward'

/** A pass of the transform handles a power of two up to `2^MAX_RADIX_BITS`. */
const MAX_RADIX_BITS = 7
/** Tables of `twiddle` by length. */
const twiddles = perDevice(() => new Map<number, Tensor>())
/** Tensors of `chirp` by length, direction and shift. */
const chirps = perDevice(() => new Map<string, [Tensor, Tensor, Tensor]>())

/** Radices of the passes for length `n`: its odd prime factors up to 13, then as few powers of two up to 128 as possible. */
function radices(n: number): number[] | undefined {
  const out: number[] = []
  let rest = n
  for (const r of [3, 5, 7, 11, 13]) {
    for (; rest % r === 0; rest /= r) out.push(r)
  }
  const bits = Math.log2(rest)
  if (!Number.isInteger(bits)) return undefined
  const passes = Math.ceil(bits / MAX_RADIX_BITS)
  for (let k = 0; k < passes; k++) out.push(2 ** Math.floor((bits + k) / passes))
  return out
}

/** `exp(-2 pi i j / n)` for `j < n`. */
function twiddle(n: number): Tensor {
  let table = twiddles().get(n)
  if (!table) {
    const data = new Float32Array(2 * n)
    for (let j = 0; j < n; j++) {
      data[2 * j] = Math.cos((2 * Math.PI * j) / n)
      data[2 * j + 1] = -Math.sin((2 * Math.PI * j) / n)
    }
    table = keep(tensor(data, { dtype: 'complex64' }))
    twiddles().set(n, table)
  }
  return table
}

/**
 * Kernel of one Stockham pass of radix `r`: each thread loads `r` elements, transforms them in registers and stores
 * the `r` results, so a pass reads and writes every element once.
 *
 * With `p` the product of the radices of the earlier passes, the input is indexed as `(m, j, k)` and the output as
 * `(j, q, k)` with `m, q < r` and `k < p`: `out[j, q, k] = sum_m in[m, j, k] w^(m k) exp(-2 pi i m q / r)` with
 * `w = exp(-2 pi i / (p r))`. The sum is a radix 2 transform if `r` is a power of two and is written out otherwise.
 * The inverse transform conjugates on load and store.
 */
const stage = (r: number) => (): string => {
  const each = (f: (m: number) => string): string => Array.from({ length: r }, (_, m) => f(m)).join('\n  ')
  const rotate = (x: string, turns: number): string => {
    if (turns === 0) return x
    return `cmul(${x}, vec2<f32>(${Math.cos(2 * Math.PI * turns)}, ${-Math.sin(2 * Math.PI * turns)}))`
  }
  const bits = Math.log2(r)
  let slot = (m: number): number => m
  let result = (q: number): string => `(${Array.from({ length: r }, (_, m) => rotate(`x${m}`, ((m * q) % r) / r)).join(' + ')})`
  const butterflies: string[] = []
  if (Number.isInteger(bits)) {
    // bit reversed slots
    slot = (m) => parseInt(m.toString(2).padStart(bits, '0').split('').reverse().join(''), 2)
    result = (q) => `x${q}`
    for (let half = 1; half < r; half *= 2) {
      for (let a = 0; a < r; a += 2 * half) {
        for (let b = a; b < a + half; b++) {
          butterflies.push(`t = ${rotate(`x${b + half}`, (b - a) / (2 * half))}; x${b + half} = x${b} - t; x${b} += t;`)
        }
      }
    }
  }
  return `${PRELUDE}
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> T: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> O: array<vec2<f32>>;
fn wrap(a: i32, n: i32) -> i32 { return select(a, a - n, a >= n); }`)}
  let n = M[2]; let s = M[3]; let p = M[4]; let blocks = n / (p * ${r});
  let k = (i / s) % p;
  let j = (i / (s * p)) % blocks;
  let row = i / (s * p * blocks) * n * s + i % s;
  let load = k + p * j + M[8];
  let store = k + p * ${r} * j + M[9];
  let sign = vec2<f32>(1.0, f32(M[5]));
  ${each((m) => `var x${slot(m)} = cmul(X[M[7] + row + wrap(load + ${m} * (n / ${r}), n) * s] * sign, T[${m} * k * blocks]);`)}
  var t: vec2<f32>;
  ${butterflies.join('\n  ')}
  ${each((q) => `O[row + wrap(store + ${q} * p, n) * s] = ${result(q)} * sign * bitcast<f32>(M[6]);`)}
}`
}

/**
 * Stockham transform of the contiguous complex tensor `x` along `dim`, whose length has only small prime factors.
 *
 * `shift` moves the origin and the zero frequency, as `fftshift(fft(ifftshift(x)))` does for half the length; the
 * shifts are part of the first and last pass. `x` is freed after the first pass if it is `owned`, so that at most
 * two buffers besides the input of the caller are alive.
 */
function transform(x: Tensor, dim: number, inverse: boolean, scale: number, shift = 0, owned = false): Tensor {
  const n = x.shape[dim]
  const stride = x.shape.slice(dim + 1).reduce((a, b) => a * b, 1)
  if (backend() === 'cpu') {
    // the cpu kernel runs all passes of a line in the cache of its thread
    const out = Tensor.empty(x.shape, 'complex64')
    const meta = new Int32Array(9)
    meta.set([n, stride, x.size / n, x.offset, shift, Number(inverse)], 2)
    new Float32Array(meta.buffer)[8] = scale
    run('fft', () => '', meta, [{ buffer: x.storage.buffer }, { buffer: out.storage.buffer, write: true }], x.size)
    if (owned) x.dispose()
    return out
  }
  const table = twiddle(n)
  const factors = radices(n)!
  let current = x
  let done = 1
  factors.forEach((r, k) => {
    const out = Tensor.empty(x.shape, 'complex64')
    const last = k === factors.length - 1
    const meta = new Int32Array(10)
    meta.set([n, stride, done, inverse ? -1 : 1], 2)
    new Float32Array(meta.buffer)[6] = last ? scale : 1
    meta.set([current.offset, k === 0 ? shift : 0, last ? shift : 0], 7)
    run(
      `fft:${r}`,
      stage(r),
      meta,
      [{ buffer: current.storage.buffer }, { buffer: table.storage.buffer }, { buffer: out.storage.buffer, write: true }],
      out.size / r,
    )
    if (owned || current !== x) current.dispose()
    current = out
    done *= r
  })
  return current
}

/**
 * Input and output chirp of the Bluestein transform and the transform of the zero padded, wrapped conjugate chirp.
 *
 * The chirp is `exp(-/+ i pi k^2 / n)`. The input and output chirp include the phases that move origin and zero
 * frequency by `shift`.
 */
function chirp(n: number, m: number, inverse: boolean, shift: number): [Tensor, Tensor, Tensor] {
  const key = `${n}:${inverse}:${shift}`
  let cached = chirps().get(key)
  if (!cached) {
    const phase = (j: number): [number, number] => {
      const angle = (Math.PI * (((j % (2 * n)) + 2 * n) % (2 * n))) / n
      return [Math.cos(angle), (inverse ? 1 : -1) * Math.sin(angle)]
    }
    const [input, output, kernel] = [n, n, m].map((length) => new Float32Array(2 * length))
    for (let k = 0; k < n; k++) {
      input.set(phase(k * k - 2 * k * shift), 2 * k)
      output.set(phase(k * k - 2 * k * shift + 2 * shift * shift), 2 * k)
      kernel.set(phase(-k * k), 2 * k)
      kernel.set(phase(-k * k), 2 * ((m - k) % m))
    }
    const [w, v, b] = [input, output, kernel].map((data) => tensor(data, { dtype: 'complex64' }))
    cached = keep([w, v, transform(b, 0, false, 1, 0, true)])
    chirps().set(key, cached)
  }
  return cached
}

/**
 * Bluestein transform along `dim` for lengths with large prime factors, as a convolution of a length with small ones.
 *
 * `shift` and `owned` as for `transform`.
 */
function bluestein(x: Tensor, dim: number, inverse: boolean, scale: number, shift = 0, owned = false): Tensor {
  const n = x.shape[dim]
  const m = Math.min(...[1, 3, 5].map((odd) => odd * 2 ** Math.ceil(Math.log2((2 * n - 1) / odd))))
  const [w, v, kernel] = chirp(n, m, inverse, shift)
  return tidy(() => {
    const padded = contiguous(pad(mul(moveaxis(x, dim, -1), w), [[0, m - n]]))
    if (owned) x.dispose()
    const spectrum = transform(padded, x.rank - 1, false, 1, 0, true)
    const product = mul(spectrum, kernel)
    spectrum.dispose()
    const convolved = transform(product, x.rank - 1, true, scale / m, 0, true)
    return contiguous(moveaxis(mul(narrow(convolved, -1, 0, n), v), -1, dim))
  })
}

/** Transform `x` as a complex tensor along each of `dims`, without recording a gradient. */
function transformAll(x: Tensor, dims: number[], norm: FFTNorm, inverse: boolean, centered: boolean): Tensor {
  return noGrad(() => {
    let current = contiguous(cast(x, 'complex64'))
    for (const dim of dims) {
      const n = x.shape[dim]
      if (n === 0) throw new Error(`fft: dimension ${dim} of shape [${x.shape}] is empty`)
      if (n === 1) continue
      let scale = 1
      if (norm === 'ortho') scale = 1 / Math.sqrt(n)
      else if ((norm === 'backward') === inverse) scale = 1 / n
      const along = radices(n) ? transform : bluestein
      current = along(current, dim, inverse, scale, centered ? n >> 1 : 0, current !== x)
    }
    return current === x ? current.detach() : current
  })
}

/** Normalisation of the adjoint transform. */
const DUAL: Record<FFTNorm, FFTNorm> = { backward: 'forward', ortho: 'ortho', forward: 'backward' }

/**
 * Discrete Fourier transform along `dims`, by default the last dimension, as `torch.fft.fftn`.
 *
 * `X[k] = sum_j x[j] exp(-2 pi i j k / n)` along each dimension of length `n`, scaled according to `norm`. Any length
 * is supported: lengths with prime factors up to 13 by a mixed radix transform, others by the algorithm of Bluestein.
 * The result is `complex64`; real input is converted. Differentiable.
 *
 * With `centered` the origin and the zero frequency are in the centre of the dimensions: `fftshift(fft(ifftshift(x)))`
 * at no extra cost.
 *
 * @param x - Tensor to transform.
 * @param dims - Dimensions to transform.
 * @param norm - `'backward'` does not scale, `'forward'` scales by `1/n` and `'ortho'` by `1/sqrt(n)`, which makes the
 *   transform unitary.
 * @param centered - Whether index `n // 2` is the origin in both domains.
 * @throws If a transformed dimension is empty.
 */
export function fft(x: Tensor, dims: number | number[] = -1, norm: FFTNorm = 'backward', centered = false): Tensor {
  const axes = normalizeDims(dims, x.rank)
  return record(transformAll(x, axes, norm, false, centered), [x], (g) => [ifft(g, axes, DUAL[norm], centered)], [])
}

/**
 * Inverse discrete Fourier transform along `dims`, by default the last dimension, as `torch.fft.ifftn`.
 *
 * `x[j] = sum_k X[k] exp(2 pi i j k / n)` along each dimension of length `n`, scaled according to `norm`. See `fft` for
 * the lengths and for `centered`.
 *
 * @param x - Tensor to transform.
 * @param dims - Dimensions to transform.
 * @param norm - `'backward'` scales by `1/n`, `'forward'` does not scale and `'ortho'` scales by `1/sqrt(n)`.
 * @param centered - Whether index `n // 2` is the origin in both domains.
 */
export function ifft(x: Tensor, dims: number | number[] = -1, norm: FFTNorm = 'backward', centered = false): Tensor {
  const axes = normalizeDims(dims, x.rank)
  return record(transformAll(x, axes, norm, true, centered), [x], (g) => [fft(g, axes, DUAL[norm], centered)], [])
}
