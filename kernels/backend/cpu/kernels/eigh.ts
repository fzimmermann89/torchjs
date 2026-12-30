/**
 * Eigenvalues and eigenvectors of Hermitian matrices, one matrix of the batch at a time.
 *
 * The matrix is reduced to a real tridiagonal one by Householder reflections, whose eigenvalues and eigenvectors
 * come from the implicit QL iteration. A thread works on complex copies in its part of the work memory, real
 * matrices included, with the rows of the lower triangle and of the transposed eigenvectors contiguous, so that
 * all inner loops run over vectors.
 */
import { THREAD, arg, partStart, vcmul, vec2 } from './runtime'

const COMPLEX = 8
const COUNT = 9
const SIZE = 10
const MATRICES = 11
const VECTORS = 12
const VALUES = 13
const WORK = 14
const WORK_BYTES = 15
/** Relative size of an off-diagonal element that counts as zero. */
const SMALL: f64 = 7.5e-9
/** Squared norm of a column that counts as zero in a matrix with elements up to one: the inverse of a smaller norm overflows. */
const NEGLIGIBLE: f64 = 1e-30
const SWEEPS = 60

// @ts-ignore: decorator
@inline
function get(p: usize): v128 {
  return v128.load64_zero(p)
}

// @ts-ignore: decorator
@inline
function set(p: usize, value: v128): void {
  v128.store64_lane(p, value, 0)
}

// @ts-ignore: decorator
@inline
function re(x: v128): f32 {
  return f32x4.extract_lane(x, 0)
}

// @ts-ignore: decorator
@inline
function im(x: v128): f32 {
  return f32x4.extract_lane(x, 1)
}

/** `(-x, x)` twice. */
// @ts-ignore: decorator
@inline
function signed(x: f32): v128 {
  return v128.xor(f32x4.splat(x), i32x4(0x80000000, 0, 0x80000000, 0))
}

// @ts-ignore: decorator
@inline
function swapped(x: v128): v128 {
  return v128.shuffle<f32>(x, x, 1, 0, 3, 2)
}

/** `y += alpha x` for `n` complex numbers, with `x` conjugated if `conjugate`. */
function axpy(y: usize, x: usize, alpha: v128, n: i32, conjugate: bool): void {
  const real = f32x4.splat(re(alpha))
  const imaginary = signed(im(alpha))
  const flip = conjugate ? i32x4(0, 0x80000000, 0, 0x80000000) : i32x4.splat(0)
  for (; n >= 2; n -= 2, x += 16, y += 16) {
    const value = v128.xor(v128.load(x), flip)
    v128.store(y, f32x4.add(v128.load(y), f32x4.add(f32x4.mul(value, real), f32x4.mul(swapped(value), imaginary))))
  }
  if (n) {
    const value = v128.xor(get(x), flip)
    set(y, f32x4.add(get(y), f32x4.add(f32x4.mul(value, real), f32x4.mul(swapped(value), imaginary))))
  }
}

/** Sum of `x y` over `n` complex numbers, with `x` conjugated if `conjugate`. */
function dot(x: usize, y: usize, n: i32, conjugate: bool): v128 {
  const flip = conjugate ? i32x4(0, 0x80000000, 0, 0x80000000) : i32x4.splat(0)
  let sum = f32x4.splat(0)
  for (; n >= 2; n -= 2, x += 16, y += 16) sum = f32x4.add(sum, vcmul(v128.xor(v128.load(x), flip), v128.load(y)))
  if (n) sum = f32x4.add(sum, vcmul(v128.xor(get(x), flip), get(y)))
  return f32x4.add(sum, v128.shuffle<f32>(sum, sum, 2, 3, 2, 3))
}

/** `x *= alpha` for `n` complex numbers. */
function scale(x: usize, alpha: v128, n: i32): void {
  const real = f32x4.splat(re(alpha))
  const imaginary = signed(im(alpha))
  for (; n > 0; n--, x += 8) {
    const value = get(x)
    set(x, f32x4.add(f32x4.mul(value, real), f32x4.mul(swapped(value), imaginary)))
  }
}

/** The rotation `(x, y) = (c x - s y, s x + c y)` of two rows of `floats` numbers. */
function rotate(x: usize, y: usize, c: f32, s: f32, floats: i32): void {
  const cosine = f32x4.splat(c)
  const sine = f32x4.splat(s)
  for (; floats >= 4; floats -= 4, x += 16, y += 16) {
    const a = v128.load(x)
    const b = v128.load(y)
    v128.store(x, f32x4.sub(f32x4.mul(cosine, a), f32x4.mul(sine, b)))
    v128.store(y, f32x4.add(f32x4.mul(sine, a), f32x4.mul(cosine, b)))
  }
  for (; floats > 0; floats--, x += 4, y += 4) {
    const a = load<f32>(x)
    const b = load<f32>(y)
    store<f32>(x, c * a - s * b)
    store<f32>(y, s * a + c * b)
  }
}

/**
 * Reduce the Hermitian matrix in the lower triangle of `a` to the tridiagonal matrix with the diagonal `d` and
 * the off-diagonal `e`. Reflection `k` is `1 - tau[k] v v^H` with `v = (1, a[k + 2:, k])` on the indices after `k`.
 */
function tridiagonalize(a: usize, n: i32, v: usize, p: usize, w: usize, tau: usize, d: usize, e: usize): void {
  const row = <usize>n << 3
  for (let k = 0; k < n - 1; k++) {
    const m = n - k - 1
    const column = a + <usize>(k + 1) * row + (<usize>k << 3)
    const block = column + 8
    store<f64>(d + (<usize>k << 3), load<f32>(a + <usize>k * (row + 8)))
    let rest: f64 = 0
    for (let i = 0; i < m; i++) {
      const x = get(column + <usize>i * row)
      set(v + (<usize>i << 3), x)
      if (i) rest += <f64>re(x) * <f64>re(x) + <f64>im(x) * <f64>im(x)
    }
    const alphaRe = <f64>load<f32>(v)
    const alphaIm = <f64>load<f32>(v, 4)
    const zero = rest + alphaIm * alphaIm < NEGLIGIBLE
    let beta = alphaRe
    let reflection = f32x4.splat(0)
    if (!zero) {
      beta = -copysign<f64>(sqrt<f64>(alphaRe * alphaRe + alphaIm * alphaIm + rest), alphaRe)
      reflection = vec2(<f32>((beta - alphaRe) / beta), <f32>(-alphaIm / beta))
      const size = (alphaRe - beta) * (alphaRe - beta) + alphaIm * alphaIm
      scale(v + 8, vec2(<f32>((alphaRe - beta) / size), <f32>(-alphaIm / size)), m - 1)
    }
    store<f64>(e + (<usize>k << 3), beta)
    set(tau + (<usize>k << 3), reflection)
    set(v, vec2(1, 0))
    if (zero) continue
    // p = tau A v from the rows of the lower triangle
    memory.fill(p, 0, <usize>m << 3)
    for (let i = 0; i < m; i++) {
      const r = block + <usize>i * row
      const at = p + (<usize>i << 3)
      set(at, f32x4.add(get(at), dot(r, v, i + 1, false)))
      axpy(p, r, get(v + (<usize>i << 3)), i, true)
    }
    scale(p, reflection, m)
    // w = p - tau / 2 (p^H v) v, and A -= v w^H + w v^H
    memory.copy(w, p, <usize>m << 3)
    axpy(w, v, vcmul(f32x4.mul(reflection, f32x4.splat(-0.5)), dot(p, v, m, true)), m, false)
    for (let i = 0; i < m; i++) {
      const r = block + <usize>i * row
      axpy(r, w, f32x4.neg(get(v + (<usize>i << 3))), i + 1, true)
      axpy(r, v, f32x4.neg(get(w + (<usize>i << 3))), i + 1, true)
    }
    for (let i = 1; i < m; i++) set(column + <usize>i * row, get(v + (<usize>i << 3)))
  }
  store<f64>(d + (<usize>(n - 1) << 3), load<f32>(a + <usize>(n - 1) * (row + 8)))
  store<f64>(e + (<usize>(n - 1) << 3), 0)
}

/** The product `q` of the reflections that `tridiagonalize` left in `a` and `tau`, transposed. */
function reflections(a: usize, q: usize, n: i32, v: usize, t: usize, tau: usize): void {
  const row = <usize>n << 3
  memory.fill(q, 0, <usize>n * row)
  for (let i = 0; i < n; i++) store<f32>(q + <usize>i * (row + 8), 1)
  for (let k = n - 2; k >= 0; k--) {
    const reflection = get(tau + (<usize>k << 3))
    if (re(reflection) == 0 && im(reflection) == 0) continue
    const m = n - k - 1
    const column = a + <usize>(k + 1) * row + (<usize>k << 3)
    const block = q + <usize>(k + 1) * (row + 8)
    set(v, vec2(1, 0))
    for (let i = 1; i < m; i++) set(v + (<usize>i << 3), get(column + <usize>i * row))
    // q -= tau v (v^H q)
    memory.fill(t, 0, <usize>m << 3)
    for (let i = 0; i < m; i++) axpy(t, block + <usize>i * row, v128.xor(get(v + (<usize>i << 3)), i32x4(0, 0x80000000, 0, 0)), m, false)
    for (let i = 0; i < m; i++) axpy(block + <usize>i * row, t, f32x4.neg(vcmul(reflection, get(v + (<usize>i << 3)))), m, false)
  }
  for (let i = 1; i < n; i++) {
    for (let j = 0; j < i; j++) {
      const upper = q + <usize>j * row + (<usize>i << 3)
      const lower = q + <usize>i * row + (<usize>j << 3)
      const value = load<u64>(upper)
      store<u64>(upper, load<u64>(lower))
      store<u64>(lower, value)
    }
  }
}

/**
 * Implicit QL iteration on the tridiagonal matrix `(d, e)`: `d` becomes the eigenvalues, and the rows of `z`, which
 * hold the columns of the basis the matrix is given in, the eigenvectors.
 */
function diagonalize(d: usize, e: usize, z: usize, n: i32): void {
  const row = <usize>n << 3
  for (let l = 0; l < n; l++) {
    for (let sweep = 0; sweep < SWEEPS; sweep++) {
      let m = l
      for (; m < n - 1; m++) {
        const size = abs<f64>(load<f64>(d + (<usize>m << 3))) + abs<f64>(load<f64>(d + (<usize>m << 3), 8))
        if (abs<f64>(load<f64>(e + (<usize>m << 3))) <= SMALL * size) break
      }
      if (m == l) break
      const dl = load<f64>(d + (<usize>l << 3))
      const el = load<f64>(e + (<usize>l << 3))
      let g = (load<f64>(d + (<usize>l << 3), 8) - dl) / (2 * el)
      let r = sqrt<f64>(g * g + 1)
      g = load<f64>(d + (<usize>m << 3)) - dl + el / (g + copysign<f64>(r, g))
      let s: f64 = 1
      let c: f64 = 1
      let p: f64 = 0
      let i = m - 1
      for (; i >= l; i--) {
        const at = <usize>i << 3
        const f = s * load<f64>(e + at)
        const b = c * load<f64>(e + at)
        r = sqrt<f64>(f * f + g * g)
        store<f64>(e + at, r, 8)
        if (r == 0) {
          store<f64>(d + at, load<f64>(d + at, 8) - p, 8)
          store<f64>(e + (<usize>m << 3), 0)
          break
        }
        s = f / r
        c = g / r
        g = load<f64>(d + at, 8) - p
        r = (load<f64>(d + at) - g) * s + 2 * c * b
        p = s * r
        store<f64>(d + at, g + p, 8)
        g = c * r - b
        rotate(z + <usize>i * row, z + <usize>(i + 1) * row, <f32>c, <f32>s, n << 1)
      }
      if (r == 0 && i >= l) continue
      store<f64>(d + (<usize>l << 3), dl - p)
      store<f64>(e + (<usize>l << 3), g)
      store<f64>(e + (<usize>m << 3), 0)
    }
  }
}

/**
 * Eigenvalues in ascending order and eigenvectors in columns of `COUNT` Hermitian matrices of size `SIZE`, of
 * which the lower triangle is read. `WORK` holds `16 n^2 + 64 n` bytes for each thread.
 */
export function eigh(job: usize, part: i32, parts: i32): void {
  const complex = arg(job, COMPLEX) != 0
  const n = arg(job, SIZE)
  const size: usize = complex ? 8 : 4
  const row = <usize>n << 3
  const a = <usize>arg(job, WORK) + THREAD * <usize>arg(job, WORK_BYTES)
  const z = a + <usize>n * row
  const v = z + <usize>n * row
  const p = v + row
  const w = p + row
  const t = w + row
  const tau = t + row
  const d = tau + row
  const e = d + row
  const end = partStart(arg(job, COUNT), part + 1, parts)
  for (let matrix = partStart(arg(job, COUNT), part, parts); matrix < end; matrix++) {
    const source = <usize>arg(job, MATRICES) + <usize>matrix * <usize>n * <usize>n * size
    for (let r = 0; r < n; r++) {
      for (let c = 0; c <= r; c++) {
        const from = source + (<usize>r * <usize>n + <usize>c) * size
        set(a + <usize>r * row + (<usize>c << 3), complex ? get(from) : vec2(load<f32>(from), 0))
      }
    }
    tridiagonalize(a, n, v, p, w, tau, d, e)
    reflections(a, z, n, v, t, tau)
    diagonalize(d, e, z, n)
    const values = <usize>arg(job, VALUES) + ((<usize>matrix * <usize>n) << 2)
    const vectors = <usize>arg(job, VECTORS) + <usize>matrix * <usize>n * <usize>n * size
    for (let j = 0; j < n; j++) {
      // the smallest of the eigenvalues that are left
      let least = j
      for (let k = j + 1; k < n; k++) if (load<f64>(d + (<usize>k << 3)) < load<f64>(d + (<usize>least << 3))) least = k
      const value = load<f64>(d + (<usize>least << 3))
      store<f64>(d + (<usize>least << 3), load<f64>(d + (<usize>j << 3)))
      store<f32>(values + (<usize>j << 2), <f32>value)
      // the rotations leave the length of a vector with a rounding error per rotation
      const vector = z + <usize>least * row
      let length: f64 = 0
      for (let r: usize = 0; r < row; r += 4) length += <f64>load<f32>(vector + r) * <f64>load<f32>(vector + r)
      const unit = f32x4.splat(<f32>(1 / sqrt<f64>(length)))
      for (let r = 0; r < n; r++) {
        const to = vectors + (<usize>r * <usize>n + <usize>j) * size
        const element = f32x4.mul(get(vector + (<usize>r << 3)), unit)
        if (complex) set(to, element)
        else store<f32>(to, re(element))
      }
      memory.copy(vector, z + <usize>j * row, row)
    }
  }
}
