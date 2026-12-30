/**
 * Linear algebra on batches of matrices in the last two dimensions.
 *
 * The factorisations run as compute kernels in which one GPU thread handles one matrix of the batch and works in
 * place in the output buffers. They are meant for many small matrices; a matrix that needs too much work for a
 * single thread is rejected. Failures that PyTorch reports as errors (singular or indefinite matrices) show up as
 * non-finite values, because nothing is read back from the GPU.
 */
import { META_HEADER, backend, defineKernels, kernelHead, run } from '../backend/device.ts'
import { isComplex, isFloating, promote } from './dtype.ts'
import type { DType } from './dtype.ts'
import { takeAlongDim } from './gather.ts'
import { broadcastShapes, cast, copy, where } from './map.ts'
import { matmul } from './reduce.ts'
import { Tensor, record, sizeOf, tensor, tidy } from './tensor.ts'
import type { Shape } from './tensor.ts'
import { adjoint, arange, broadcastTensors, cat, expand, eye, flip, normalizeDim, pad, reshape, select, stack, zeros } from './views.ts'

/** Largest number of inner loop iterations a single GPU thread does for one matrix in a direct factorisation. */
const MAX_WORK = 5e7
/** Inner loop iterations of a thread after which a Jacobi iteration continues in the next dispatch. */
const DISPATCH_WORK = 5e6
/** Size from which `eigh` rotates all pairs of a matrix in parallel, where one thread per element is the fast way. */
const PARALLEL_SIZE = 48
/** Whether matrices of size `n` are diagonalised by the parallel Jacobi iteration. */
const isParallel = (n: number): boolean => n >= PARALLEL_SIZE && backend() === 'gpu'
/** Largest matrix size of the parallel Jacobi iteration. */
const MAX_PARALLEL = 4096
/** Largest number of Jacobi sweeps. Each matrix stops as soon as a sweep rotates nothing. */
const MAX_SWEEPS = 30
/** Spacing of float32 at one. */
const EPSILON = 2 ** -23

/** WGSL for the arithmetic of the matrix element type `T` and the Jacobi rotation. */
const scalars = (dtype: DType): string => `
${
  isComplex(dtype)
    ? `alias T = vec2<f32>;
fn tmul(a: T, b: T) -> T { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn tdiv(a: T, b: T) -> T {
  let s = max(abs(b.x), abs(b.y));
  let c = b / s;
  return vec2<f32>(a.x * c.x + a.y * c.y, a.y * c.x - a.x * c.y) / (s * dot(c, c));
}
fn tconj(a: T) -> T { return vec2<f32>(a.x, -a.y); }
fn tabs2(a: T) -> f32 { return dot(a, a); }
fn tabs(a: T) -> f32 {
  let large = max(abs(a.x), abs(a.y));
  if (large == 0.0) { return 0.0; }
  return large * length(a / large);
}
fn tphase(a: T) -> T { return a / tabs(a); }
fn treal(a: T) -> f32 { return a.x; }
fn timag(a: T) -> f32 { return a.y; }
fn tlift(a: f32) -> T { return vec2<f32>(a, 0.0); }
fn tpair(a: T) -> vec2<f32> { return a; }
fn tfrom(a: vec2<f32>) -> T { return a; }`
    : `alias T = f32;
fn tmul(a: T, b: T) -> T { return a * b; }
fn tdiv(a: T, b: T) -> T { return a / b; }
fn tconj(a: T) -> T { return a; }
fn tabs2(a: T) -> f32 { return a * a; }
fn tabs(a: T) -> f32 { return abs(a); }
fn tphase(a: T) -> T { return select(1.0, -1.0, a < 0.0); }
fn treal(a: T) -> f32 { return a; }
fn timag(a: T) -> f32 { return 0.0; }
fn tlift(a: f32) -> T { return a; }
fn tpair(a: T) -> vec2<f32> { return vec2<f32>(a, 0.0); }
fn tfrom(a: vec2<f32>) -> T { return a.x; }`
}
// rotation that diagonalises [[app, g], [g, aqq]] as (tangent, sine, sine / (1 + cosine))
fn rotation(app: f32, aqq: f32, g: f32) -> vec3<f32> {
  let theta = (aqq - app) / (2.0 * g);
  let t = select(1.0, -1.0, theta < 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
  let c = 1.0 / sqrt(t * t + 1.0);
  return vec3<f32>(t, t * c, t * c / (1.0 + c));
}
// index that moves to place j of n in one step of the round robin, which keeps index 0 in its place
fn origin(j: i32, n: i32) -> i32 {
  if (j == 0) { return 0; }
  if (j == 1) { return 2; }
  if (j % 2 == 1) { return j - 2; }
  if (j == n - 2) { return n - 1; }
  return j + 2;
}`

/** A kernel on the matrices of a batch for both dtypes. */
type MatrixKernel = (dtype: DType) => [key: string, wgsl: () => string]

/**
 * Declare the kernel `linalg:name`, which runs `body` once per element `i`, usually a matrix of the batch.
 * `buffers` gives the element type of each buffer by its name, `T` being the dtype of the matrices. A kernel that
 * the CPU backend never runs is declared without variants, so that its build leaves it out.
 */
const matrixKernel = (name: string, buffers: Record<string, string>, body: string, variants: [DType][] = [['float32'], ['complex64']]): MatrixKernel =>
  defineKernels<[DType]>(`linalg:${name}`, variants, (dtype) => {
    const declarations = Object.entries(buffers).map(([buffer, type], k) => `@group(0) @binding(${k + 1}) var<storage, read_write> ${buffer}: array<${type}>;`)
    return `${scalars(dtype)}\n${kernelHead(declarations.join('\n'))}\n${body}\n}`
  })

/** Run `kernel` on `count` elements, each with about `work` inner loop iterations. `params` are `M[2], M[3], ...` in the kernel. */
function kernel(source: MatrixKernel, dtype: DType, tensors: Tensor[], params: number[], count: number, work: number): void {
  const meta = new Int32Array(META_HEADER + params.length)
  meta.set(params, META_HEADER)
  run(
    ...source(dtype),
    meta,
    tensors.map((t) => ({ buffer: t.storage.buffer, write: true })),
    count,
    work,
  )
}

/** Reject matrices whose factorisation takes more than `MAX_WORK` inner loop iterations on one thread. */
function guard(name: string, shape: Shape, work: number): void {
  if (work > MAX_WORK) throw new Error(`${name}: matrices of [${shape.slice(-2)}] need too much work for one GPU thread`)
}

/**
 * Run the sweeps of a Jacobi kernel over the pairs `p < q < n`, where one pair costs `pairWork`.
 *
 * Small matrices do all sweeps in one dispatch. For large ones a dispatch covers a range of `p` of one sweep, so
 * that no dispatch runs for long. The kernel gets the range, the number of sweeps over it and flags for the first
 * and the last dispatch after `sizes`, and keeps `(converged, rotations of the sweep)` per matrix in its last buffer.
 */
function jacobi(source: MatrixKernel, dtype: DType, tensors: Tensor[], sizes: number[], pairWork: number, batch: number): void {
  const n = sizes.at(-1)!
  const ranges: [number, number][] = []
  let [start, work] = [0, 0]
  for (let p = 0; p < n - 1; p++) {
    work += (n - 1 - p) * pairWork
    if (work >= DISPATCH_WORK || p === n - 2) {
      ranges.push([start, p + 1])
      ;[start, work] = [p + 1, 0]
    }
  }
  if (!ranges.length) ranges.push([0, 0])
  const sweepWork = (n * (n - 1) * pairWork) / 2
  const repeats = ranges.length === 1 ? Math.max(1, Math.min(MAX_SWEEPS, Math.floor(DISPATCH_WORK / sweepWork))) : 1
  const calls: number[][] = []
  for (let sweep = 0; sweep < MAX_SWEEPS; sweep += repeats) {
    for (const range of ranges) calls.push([...range, Math.min(repeats, MAX_SWEEPS - sweep)])
  }
  const state = Tensor.empty([batch, 2], 'int32')
  calls.forEach((call, k) => kernel(source, dtype, [...tensors, state], [...sizes, ...call, Number(k === 0), Number(k === calls.length - 1)], batch, (call[2] * (call[1] - call[0]) * n * pairWork) / 2))
  state.dispose()
}

/** `x` as a floating tensor: integers and booleans become `float32`. */
const floating = (x: Tensor): Tensor => (isFloating(x.dtype) ? x : cast(x, 'float32'))

/** Contiguous copy of the values of `x`, broadcast to `shape`, that a kernel may overwrite. */
const fresh = (x: Tensor, shape: Shape = x.shape, dtype: DType = x.dtype): Tensor => copy(expand(cast(x.detach(), dtype), shape))

/** Reject matrices that are too large for the parallel Jacobi iteration. */
function limit(name: string, n: number): void {
  if (n > MAX_PARALLEL) throw new Error(`${name}: matrices of size ${n} are too large, the limit is ${MAX_PARALLEL}`)
}

/** Size `n` of the square matrices `x [..., n, n]`, or an error naming the function `name`. */
function squareSize(x: Tensor, name: string): number {
  const [m, n] = x.shape.slice(-2)
  if (x.rank < 2 || m !== n) throw new Error(`${name} needs square matrices, got shape [${x.shape}]`)
  return n
}

/** Boolean mask `[rows, columns]` of the upper or lower triangle including the diagonal. */
function triangle(rows: number, columns: number, upper: boolean): Tensor {
  const mask = Int32Array.from({ length: rows * columns }, (_, e) => {
    const [r, c] = [Math.floor(e / columns), e % columns]
    return Number(upper ? c >= r : c <= r)
  })
  return cast(tensor(mask, { shape: [rows, columns] }), 'bool')
}

/** Largest magnitude of each matrix `[..., 1, 1]`, one for matrices of zeros. */
function magnitude(x: Tensor): Tensor {
  const largest = x.abs().max([-2, -1], true)
  return where(largest.gt(0), largest, 1)
}

/**
 * Cyclic Jacobi iteration of the Hermitian matrices `A` in place, one matrix per thread: the eigenvectors go to the
 * columns of `V` and, in the last dispatch, the eigenvalues in ascending order to `W`.
 */
const EIGH = matrixKernel(
  'eigh',
  { A: 'T', V: 'T', W: 'f32', D: 'i32' },
  `
  let n = M[2];
  let o = i * n * n;
  if (M[6] == 1) {
    D[2 * i] = 0;
    for (var r = 0; r < n; r++) {
      for (var c = 0; c < n; c++) {
        V[o + r * n + c] = tlift(f32(r == c));
        if (c > r) { A[o + r * n + c] = tconj(A[o + c * n + r]); }
      }
    }
  }
  for (var sweep = 0; sweep < M[5] && D[2 * i] == 0; sweep++) {
    var rotations = select(D[2 * i + 1], 0, M[3] == 0);
    for (var p = M[3]; p < M[4]; p++) {
      for (var q = p + 1; q < n; q++) {
        let apq = A[o + p * n + q];
        let app = treal(A[o + p * n + p]);
        let aqq = treal(A[o + q * n + q]);
        let g = tabs(apq);
        if (g <= ${EPSILON / 4} * (abs(app) + abs(aqq))) { continue; }
        rotations++;
        let rot = rotation(app, aqq, g);
        let e = tphase(tconj(apq));
        for (var k = 0; k < n; k++) {
          let ap = A[o + k * n + p];
          let aq = A[o + k * n + q];
          A[o + k * n + p] = ap - rot.y * (tmul(e, aq) + rot.z * ap);
          A[o + k * n + q] = aq + rot.y * (tmul(tconj(e), ap) - rot.z * aq);
          let vp = V[o + k * n + p];
          let vq = V[o + k * n + q];
          V[o + k * n + p] = vp - rot.y * (tmul(e, vq) + rot.z * vp);
          V[o + k * n + q] = vq + rot.y * (tmul(tconj(e), vp) - rot.z * vq);
        }
        for (var k = 0; k < n; k++) {
          let ap = A[o + p * n + k];
          let aq = A[o + q * n + k];
          A[o + p * n + k] = ap - rot.y * (tmul(tconj(e), aq) + rot.z * ap);
          A[o + q * n + k] = aq + rot.y * (tmul(e, ap) - rot.z * aq);
        }
        A[o + p * n + q] = tlift(0.0);
        A[o + q * n + p] = tlift(0.0);
        A[o + p * n + p] = tlift(app - rot.x * g);
        A[o + q * n + q] = tlift(aqq + rot.x * g);
      }
    }
    D[2 * i + 1] = rotations;
    if (M[4] >= n - 1 && rotations == 0) { D[2 * i] = 1; }
  }
  if (M[7] == 1) {
    let w = i * n;
    for (var j = 0; j < n; j++) { W[w + j] = treal(A[o + j * n + j]); }
    for (var j = 0; j < n - 1; j++) {
      var least = j;
      for (var k = j + 1; k < n; k++) { if (W[w + k] < W[w + least]) { least = k; } }
      if (least == j) { continue; }
      let value = W[w + j];
      W[w + j] = W[w + least];
      W[w + least] = value;
      for (var r = 0; r < n; r++) {
        let vector = V[o + r * n + j];
        V[o + r * n + j] = V[o + r * n + least];
        V[o + r * n + least] = vector;
      }
    }
  }`,
  // the CPU backend has `kernels/eigh.ts` in its place
  [],
)

/**
 * Element `i` of `A` and of `V` after the rotations of the pairs `(2k, 2k + 1)` in rows and columns, moved one
 * place on in the round robin, so that the next pairs are again `(2k, 2k + 1)`. Each element finds the rotations
 * of its row and of its column itself, which takes one kernel per step.
 */
const PARALLEL = matrixKernel(
  'parallel',
  { A: 'T', V: 'T', AN: 'T', VN: 'T' },
  `
  let n = M[2];
  let column = i % n;
  let row = (i / n) % n;
  let o = i - row * n - column;
  let r = origin(row, n);
  let c = origin(column, n);
  let rp = r ^ 1;
  let cp = c ^ 1;
  // rotations of the pairs of r and of c as (sine * tau, factor of the partner, change of the diagonal)
  var rotations: array<vec4<f32>, 2>;
  for (var k = 0; k < 2; k++) {
    let j = select(c, r, k == 0);
    let p = j - j % 2;
    let apq = A[o + p * n + p + 1];
    let app = treal(A[o + p * n + p]);
    let aqq = treal(A[o + (p + 1) * n + p + 1]);
    let g = tabs(apq);
    rotations[k] = vec4<f32>(0.0);
    // relative to both diagonal elements, which keeps small eigenvalues of positive definite matrices accurate
    if (g > ${EPSILON / 4} * sqrt(abs(app * aqq))) {
      let rot = rotation(app, aqq, g);
      let e = tphase(tconj(apq));
      let sign = select(-1.0, 1.0, j > p);
      rotations[k] = vec4<f32>(rot.y * rot.z, tpair(sign * rot.y * select(e, tconj(e), j > p)), sign * rot.x * g);
    }
  }
  let rr = rotations[0];
  let rc = rotations[1];
  let fc = tfrom(rc.yz);
  let fr = tconj(tfrom(rr.yz));
  let x = A[o + r * n + c];
  let x1 = x - rc.x * x + tmul(fc, A[o + r * n + cp]);
  let y = A[o + rp * n + c];
  let y1 = y - rc.x * y + tmul(fc, A[o + rp * n + cp]);
  var value = x1 - rr.x * x1 + tmul(fr, y1);
  if (r == c) { value = tlift(treal(x) + rr.w); }
  if (rp == c && any(rr.yz != vec2<f32>(0.0))) { value = tlift(0.0); }
  AN[i] = value;
  let v = V[o + row * n + c];
  VN[i] = v - rc.x * v + tmul(fc, V[o + row * n + cp]);`,
  [],
)

/**
 * Diagonalise the Hermitian matrices `a [batch, n, n]` with even `n` by a Jacobi iteration that rotates `n / 2`
 * disjoint pairs at once, in round robin order. Returns the diagonal `[batch, n]` and the eigenvectors, unsorted.
 *
 * The number of sweeps is fixed, as nothing is read back.
 */
function jacobiParallel(a: Tensor): [values: Tensor, vectors: Tensor] {
  const [batch, n] = a.shape
  const matrices = [fresh(a), Tensor.empty(a.shape, a.dtype)]
  const vectors = [fresh(eye(n, a.dtype), a.shape), Tensor.empty(a.shape, a.dtype)]
  const steps = 2 * Math.ceil(parallelSweeps(n) / 2) * (n - 1)
  for (let step = 0; step < steps; step++) {
    const [from, to] = [step % 2, 1 - (step % 2)]
    kernel(PARALLEL, a.dtype, [matrices[from], vectors[from], matrices[to], vectors[to]], [n], a.size, 16)
  }
  const values = diagonal(matrices[0]).real()
  ;[matrices[1], vectors[1]].forEach((t) => t.dispose())
  return [values, vectors[0]]
}

/** Sweeps of the parallel Jacobi iteration that reach float32 precision for matrices of size `n`. */
const parallelSweeps = (n: number): number => Math.ceil(Math.log2(n)) + 6

/** Eigenvalues `[..., n]` in ascending order and eigenvectors of scaled Hermitian matrices `a`, for large `n`. */
function eighParallel(a: Tensor): [values: Tensor, vectors: Tensor] {
  const n = a.shape.at(-1)!
  const even = n + (n % 2)
  const lower = where(triangle(n, n, false), a, 0)
  const strict = where(cast(eye(n), 'bool'), 0, lower)
  const hermitian = pad(lower.add(adjoint(strict)), [[0, even - n], [0, even - n]])
  const [diagonals, basis] = jacobiParallel(reshape(hermitian, [-1, even, even]))
  // a padded index never mixes with the others
  const w = reshape(diagonals.narrow(-1, 0, n), a.shape.slice(0, -1))
  const unscaled = reshape(basis.index(null, [0, n], [0, n]), a.shape)
  const v = unscaled.div(unscaled.norm(-2, true))
  const index = arange(n)
  // a NaN is sorted to the end, so that every eigenvalue has a rank of its own
  const key = where(w.isNaN(), Infinity, w)
  const before = key.unsqueeze(-2).lt(key.unsqueeze(-1)).logicalOr(key.unsqueeze(-2).eq(key.unsqueeze(-1)).logicalAnd(index.lt(index.unsqueeze(-1))))
  const rank = before.cast('int32').sum(-1)
  const order = rank.unsqueeze(-2).eq(index.unsqueeze(-1)).cast('int32').mul(index.cast('int32')).sum(-1)
  return [takeAlongDim(w, order, -1), takeAlongDim(v, order.unsqueeze(-2), -1)]
}

/**
 * Eigenvalues `[..., n]`, ascending and real, and eigenvectors `[..., n, n]` in columns of the Hermitian matrices
 * `x [..., n, n]`, as `torch.linalg.eigh`. Only the lower triangle of `x` is used.
 *
 * Jacobi iteration: cyclic with one GPU thread per matrix for small matrices, and with all disjoint pairs of a matrix
 * rotated in parallel from size 48 on. Differentiable; as in PyTorch the gradient of the eigenvectors is only defined
 * for distinct eigenvalues and for functions that do not depend on the phase of the eigenvectors.
 *
 * @param x - Hermitian matrices. Integers are used as `float32`.
 * @returns The eigenvalues as `float32` and the eigenvectors `v` with `x v = v diag(eigenvalues)`.
 * @throws If the matrices are not square or larger than 4096.
 */
export function eigh(x: Tensor): [eigenvalues: Tensor, eigenvectors: Tensor] {
  const a = floating(x)
  const n = squareSize(a, 'eigh')
  limit('eigh', n)
  const batch = a.shape.slice(0, -2)
  const scale = magnitude(a.detach())
  let scaled: Tensor
  let vectors: Tensor
  if (isParallel(n)) {
    ;[scaled, vectors] = tidy(() => eighParallel(a.detach().div(scale)))
  } else {
    const work = fresh(a.detach().div(scale))
    vectors = Tensor.empty(a.shape, a.dtype)
    scaled = Tensor.empty([...batch, n], 'float32')
    jacobi(EIGH, a.dtype, [work, vectors, scaled], [n], 6 * n, sizeOf(batch))
    work.dispose()
  }
  const values = scaled.mul(scale.squeeze(-1))
  scaled.dispose()
  if (!a.requiresGrad) return [values, vectors]
  // the eigenvalues get their gradient from the Rayleigh quotients, the eigenvectors from perturbation theory
  const rayleigh = (): Tensor => diagonal(matmul(adjoint(vectors), matmul(a, vectors))).real()
  const quotients = rayleigh()
  record(vectors, [a], (g) => {
    const w = rayleigh()
    const diagonalMask = cast(eye(n), 'bool')
    const gap = where(diagonalMask, 1, w.unsqueeze(-2).sub(w.unsqueeze(-1)))
    const projected = matmul(adjoint(vectors), g)
    const inner = where(diagonalMask, 0, projected.sub(adjoint(projected)).div(gap.mul(2)))
    return [matmul(vectors, matmul(inner, adjoint(vectors)))]
  })
  return [values.add(quotients.sub(quotients.detach())), vectors]
}

/**
 * One-sided Jacobi iteration on the columns of `U [m, n]`, one matrix per thread: the rotations are collected in `V`,
 * and the last dispatch writes the singular values in descending order to `S` and normalises the columns of `U`. With
 * the last parameter set to two, only columns of singular value zero are replaced.
 */
const SVD = matrixKernel(
  'svd',
  { U: 'T', V: 'T', S: 'f32', D: 'i32' },
  `
  let m = M[2];
  let n = M[3];
  let u = i * m * n;
  let v = i * n * n;
  if (M[7] == 1) {
    D[2 * i] = 0;
    for (var e = 0; e < n * n; e++) { V[v + e] = tlift(f32(e / n == e % n)); }
  }
  let tolerance = ${EPSILON} * sqrt(f32(m));
  for (var sweep = 0; sweep < M[6] && D[2 * i] == 0; sweep++) {
    var rotations = select(D[2 * i + 1], 0, M[4] == 0);
    for (var p = M[4]; p < M[5]; p++) {
      for (var q = p + 1; q < n; q++) {
        var alpha = 0.0;
        var beta = 0.0;
        var gamma = tlift(0.0);
        for (var k = 0; k < m; k++) {
          let up = U[u + k * n + p];
          let uq = U[u + k * n + q];
          alpha += tabs2(up);
          beta += tabs2(uq);
          gamma += tmul(tconj(up), uq);
        }
        let g = tabs(gamma);
        if (g <= tolerance * sqrt(alpha) * sqrt(beta)) { continue; }
        rotations++;
        let rot = rotation(alpha, beta, g);
        let e = tphase(tconj(gamma));
        for (var k = 0; k < m; k++) {
          let up = U[u + k * n + p];
          let uq = U[u + k * n + q];
          U[u + k * n + p] = up - rot.y * (tmul(e, uq) + rot.z * up);
          U[u + k * n + q] = uq + rot.y * (tmul(tconj(e), up) - rot.z * uq);
        }
        for (var k = 0; k < n; k++) {
          let vp = V[v + k * n + p];
          let vq = V[v + k * n + q];
          V[v + k * n + p] = vp - rot.y * (tmul(e, vq) + rot.z * vp);
          V[v + k * n + q] = vq + rot.y * (tmul(tconj(e), vp) - rot.z * vq);
        }
      }
    }
    D[2 * i + 1] = rotations;
    if (M[5] >= n - 1 && rotations == 0) { D[2 * i] = 1; }
  }
  if (M[8] == 1) {
    let s = i * n;
    for (var j = 0; j < n; j++) {
      var total = 0.0;
      for (var k = 0; k < m; k++) { total += tabs2(U[u + k * n + j]); }
      S[s + j] = sqrt(total);
    }
    for (var j = 0; j < n - 1; j++) {
      var top = j;
      for (var k = j + 1; k < n; k++) { if (S[s + k] > S[s + top]) { top = k; } }
      if (top == j) { continue; }
      let value = S[s + j];
      S[s + j] = S[s + top];
      S[s + top] = value;
      for (var k = 0; k < m; k++) {
        let x = U[u + k * n + j];
        U[u + k * n + j] = U[u + k * n + top];
        U[u + k * n + top] = x;
      }
      for (var k = 0; k < n; k++) {
        let x = V[v + k * n + j];
        V[v + k * n + j] = V[v + k * n + top];
        V[v + k * n + top] = x;
      }
    }
    for (var j = 0; j < n; j++) {
      let size = S[s + j];
      for (var k = 0; k < m; k++) {
        if (size > 0.0) { U[u + k * n + j] = U[u + k * n + j] / size; } else { U[u + k * n + j] = tlift(0.0); }
      }
    }
  }
  if (M[8] != 0) {
    let s = i * n;
    // columns of singular value zero: the unit vector furthest from the other columns, orthogonalised twice
    for (var j = 0; j < n; j++) {
      if (S[s + j] > 0.0) { continue; }
      var best = -1.0;
      var row = 0;
      for (var k = 0; k < m; k++) {
        var rest = 1.0;
        for (var l = 0; l < n; l++) { rest -= tabs2(U[u + k * n + l]); }
        if (rest > best) { best = rest; row = k; }
      }
      U[u + row * n + j] = tlift(1.0);
      for (var again = 0; again < 2; again++) {
        for (var l = 0; l < n; l++) {
          if (l == j) { continue; }
          var h = tlift(0.0);
          for (var k = 0; k < m; k++) { h += tmul(tconj(U[u + k * n + l]), U[u + k * n + j]); }
          for (var k = 0; k < m; k++) { U[u + k * n + j] -= tmul(h, U[u + k * n + l]); }
        }
        var total = 0.0;
        for (var k = 0; k < m; k++) { total += tabs2(U[u + k * n + j]); }
        let size = sqrt(total);
        for (var k = 0; k < m; k++) { U[u + k * n + j] = U[u + k * n + j] / size; }
      }
    }
  }`,
)

/**
 * `u [..., m, n]` with each column of singular value zero in `s [..., n]` replaced by a unit vector that is
 * orthogonal to all other columns, by the last step of `SVD`.
 */
function completed(u: Tensor, s: Tensor): Tensor {
  const [m, n] = u.shape.slice(-2)
  const out = fresh(u)
  const unused = [Tensor.empty([1], u.dtype), Tensor.empty([2], 'int32')]
  kernel(SVD, u.dtype, [out, unused[0], fresh(s), unused[1]], [m, n, 0, 0, 0, 0, 2], s.size / n, m * n)
  return out
}

/**
 * Reduced singular value decomposition `x = U diag(S) Vh` of `x [..., m, n]` with `k = min(m, n)`: `U [..., m, k]`,
 * `S [..., k]` real and descending, `Vh [..., k, n]`. As `torch.linalg.svd(x, full_matrices=False)`.
 *
 * One-sided Jacobi iteration. Matrices that are more than four times taller than wide (or wider than tall) are first
 * reduced to a square factor through the eigenvectors of their Gram matrix, and from size 48 on the decomposition
 * itself comes from these eigenvectors, which are found in parallel. In both cases singular values below `1e-6` of the
 * largest are returned as zero. Not differentiable.
 *
 * @param x - Matrices. Integers are used as `float32`.
 * @returns `U` and `Vh` with orthonormal columns and rows, and `S` as `float32`.
 * @throws If `x` has fewer than two dimensions, or `k` is larger than 4096.
 */
export function svd(x: Tensor): [U: Tensor, S: Tensor, Vh: Tensor] {
  if (x.rank < 2) throw new Error(`svd needs matrices, got shape [${x.shape}]`)
  const [m, n] = x.shape.slice(-2)
  limit('svd', Math.min(m, n))
  return tidy((): [Tensor, Tensor, Tensor] => {
    const a = floating(x).detach()
    if (m < n) {
      const [u, s, vh] = svd(adjoint(a))
      return [adjoint(vh), s, adjoint(u)]
    }
    const batch = a.shape.slice(0, -2)
    const scale = magnitude(a)
    const scaled = a.div(scale)
    if (m > 4 * n) {
      // a = q r with orthonormal q: rotate the columns by the eigenvectors of their Gram matrix and normalise, thrice
      let q = scaled
      let r = eye(n, a.dtype)
      for (let round = 0; round < 3; round++) {
        const [, v] = eigh(matmul(adjoint(q), q))
        const rotated = matmul(q, v)
        const norms = rotated.norm(-2, true)
        const kept = norms.gt(norms.max(-1, true).mul(1e-6))
        q = where(kept, rotated.div(norms), 0)
        r = matmul(where(kept, norms, 0).transpose().mul(adjoint(v)), r)
      }
      const [u, s, vh] = svd(r)
      const kept = where(s.gt(s.index('...', [0, 1]).mul(1e-6)), s, 0)
      return [completed(where(kept.gt(0).unsqueeze(-2), matmul(q, u), 0), kept), kept.mul(scale.squeeze(-1)), vh]
    }
    if (isParallel(n)) {
      // columns rotated by the eigenvectors of their Gram matrix are orthogonal; thrice, as the first Gram matrix is ill-conditioned
      let [columns, v, squares] = [scaled, eye(n, a.dtype), scaled]
      for (let round = 0; round < 3; round++) {
        const [values, vectors] = eigh(matmul(adjoint(columns), columns))
        ;[columns, v, squares] = [matmul(columns, vectors), matmul(v, vectors), values]
      }
      const s = flip(squares.clamp(0).sqrt(), -1)
      const kept = where(s.gt(s.index('...', [0, 1]).mul(1e-6)), s, 0)
      const u = where(kept.gt(0).unsqueeze(-2), flip(columns, -1).div(s.unsqueeze(-2)), 0)
      return [completed(u, kept), kept.mul(scale.squeeze(-1)), adjoint(flip(v, -1))]
    }
    // large matrices on one thread each: columns rotated by the eigenvectors of their Gram matrix need few rotations more
    let [columns, basis] = [scaled, undefined as Tensor | undefined]
    if (n >= PARALLEL_SIZE) {
      basis = flip(eigh(matmul(adjoint(scaled), scaled))[1], -1)
      columns = matmul(scaled, basis)
    }
    const u = fresh(columns)
    const v = Tensor.empty([...batch, n, n], a.dtype)
    const s = Tensor.empty([...batch, n], 'float32')
    jacobi(SVD, a.dtype, [u, v, s], [m, n], 5 * m + 2 * n, sizeOf(batch))
    if (basis) return [u, s.mul(scale.squeeze(-1)), adjoint(matmul(basis, v))]
    return [u, s.mul(scale.squeeze(-1)), adjoint(v)]
  })
}

/**
 * Singular values `[..., min(m, n)]` of `x [..., m, n]` in descending order, as `float32`. See `svd`. Not
 * differentiable.
 */
export const svdvals = (x: Tensor): Tensor => tidy(() => svd(x)[1])

/** Singular values above `max(m, n)` times the float32 precision times the largest one. */
function significant(s: Tensor, shape: Shape): Tensor {
  return s.gt(s.max(-1, true).mul(Math.max(...shape.slice(-2)) * EPSILON))
}

/**
 * Moore-Penrose pseudo inverse `[..., n, m]` of `x [..., m, n]`, as `torch.linalg.pinv`.
 *
 * Computed from the singular value decomposition; singular values up to `max(m, n)` times the `float32` precision times
 * the largest one are treated as zero. Not differentiable.
 */
export function pinv(x: Tensor): Tensor {
  return tidy(() => {
    const [u, s, vh] = svd(x)
    const inverse = where(significant(s, x.shape), s.reciprocal(), 0)
    return matmul(adjoint(vh).mul(inverse.unsqueeze(-2)), adjoint(u))
  })
}

/**
 * Frobenius (`'fro'`), spectral (`2`) or nuclear (`'nuc'`) norm `[...]` of the matrices `x [..., m, n]`, as
 * `torch.linalg.matrix_norm`.
 *
 * The Frobenius norm is the root of the sum of the squared magnitudes, the spectral norm the largest singular value and
 * the nuclear norm the sum of the singular values. Only the Frobenius norm is differentiable.
 *
 * @param x - Matrices.
 * @param ord - Which norm.
 */
export function matrixNorm(x: Tensor, ord: 'fro' | 'nuc' | 2 = 'fro'): Tensor {
  if (ord === 'fro') return x.norm([-2, -1])
  if (ord === 2) return tidy(() => svdvals(x).max(-1))
  if (ord === 'nuc') return tidy(() => svdvals(x).sum(-1))
  throw new Error(`Unknown matrix norm ${String(ord)}`)
}

/**
 * Minimum norm solution `[..., n, k]` of the least squares problems `min ||a x - b||` with `a [..., m, n]`,
 * `b [..., m, k]`, by the pseudo inverse of `a`. Differentiable with respect to `b` only.
 */
export const lstsq = (a: Tensor, b: Tensor): Tensor => tidy(() => matmul(pinv(a), b))

/**
 * Gaussian elimination with partial pivoting of `A [n, n]` in place, one matrix per thread: the right hand sides
 * `X [n, k]` are replaced by the solutions and the determinant goes to `D`.
 */
const LU = matrixKernel(
  'lu',
  { A: 'T', X: 'T', D: 'T' },
  `
  let n = M[2];
  let k = M[3];
  let a = i * n * n;
  let x = i * n * k;
  var det = tlift(1.0);
  for (var c = 0; c < n; c++) {
    var pivot = c;
    var big = tabs2(A[a + c * n + c]);
    for (var r = c + 1; r < n; r++) {
      let size = tabs2(A[a + r * n + c]);
      if (size > big) { big = size; pivot = r; }
    }
    if (pivot != c) {
      det = -det;
      for (var j = c; j < n; j++) {
        let value = A[a + c * n + j];
        A[a + c * n + j] = A[a + pivot * n + j];
        A[a + pivot * n + j] = value;
      }
      for (var j = 0; j < k; j++) {
        let value = X[x + c * k + j];
        X[x + c * k + j] = X[x + pivot * k + j];
        X[x + pivot * k + j] = value;
      }
    }
    let d = A[a + c * n + c];
    det = tmul(det, d);
    // a column of zeros needs no elimination, and the determinant is zero
    if (tabs(d) == 0.0) { continue; }
    for (var r = c + 1; r < n; r++) {
      let f = tdiv(A[a + r * n + c], d);
      for (var j = c + 1; j < n; j++) { A[a + r * n + j] -= tmul(f, A[a + c * n + j]); }
      for (var j = 0; j < k; j++) { X[x + r * k + j] -= tmul(f, X[x + c * k + j]); }
    }
  }
  for (var c = n - 1; c >= 0; c--) {
    for (var j = 0; j < k; j++) {
      var acc = X[x + c * k + j];
      for (var l = c + 1; l < n; l++) { acc -= tmul(A[a + c * n + l], X[x + l * k + j]); }
      X[x + c * k + j] = tdiv(acc, A[a + c * n + c]);
    }
  }
  D[i] = det;`,
)

/** Solutions `[..., n, k]` of `a x = b` and determinants `[...]` of `a` by Gaussian elimination with partial pivoting. */
function eliminate(a: Tensor, b: Tensor, name: string): [x: Tensor, det: Tensor] {
  const n = squareSize(a, name)
  const k = b.shape.at(-1)!
  if (b.rank < 2 || b.shape.at(-2) !== n) throw new Error(`${name}: right hand side [${b.shape}] does not fit matrices [${a.shape}]`)
  const work = n ** 3 / 3 + n * n * k
  guard(name, a.shape, work)
  const dtype = promote(floating(a).dtype, floating(b).dtype)
  const batch = broadcastShapes(a.shape.slice(0, -2), b.shape.slice(0, -2))
  const matrix = fresh(a, [...batch, n, n], dtype)
  const x = k === 0 ? Tensor.empty([...batch, n, 0], dtype) : fresh(b, [...batch, n, k], dtype)
  const det = Tensor.empty(batch, dtype)
  kernel(LU, dtype, [matrix, x, det], [n, k], sizeOf(batch), work)
  matrix.dispose()
  return [x, det]
}

/**
 * Solution `x [..., n, k]` of `a x = b` for square `a [..., n, n]` and `b [..., n, k]`, as `torch.linalg.solve` with a
 * matrix as right hand side. The leading dimensions broadcast. Differentiable in `a` and `b`.
 *
 * Gaussian elimination with partial pivoting. A singular `a` gives non-finite values and no error.
 *
 * @param a - Square matrices.
 * @param b - Right hand sides, as columns.
 * @throws If `a` is not square, `b` does not have `n` rows, or the matrices are too large for one thread.
 */
export function solve(a: Tensor, b: Tensor): Tensor {
  const [x, det] = eliminate(a, b, 'solve')
  det.dispose()
  return record(x, [a, b], (g) => {
    const gb = solve(adjoint(a), g)
    return [matmul(gb, adjoint(x)).neg(), gb]
  })
}

/**
 * Inverse of the square matrices `a [..., n, n]`, as `torch.linalg.inv`. Differentiable. A singular matrix gives
 * non-finite values and no error.
 */
export const inv = (a: Tensor): Tensor => solve(a, eye(squareSize(a, 'inv'), floating(a).dtype))

/**
 * Determinant `[...]` of the square matrices `a [..., n, n]`, as `torch.linalg.det`, from Gaussian elimination with
 * partial pivoting. Differentiable where `a` is invertible.
 */
export function det(a: Tensor): Tensor {
  const [x, out] = eliminate(a, Tensor.empty([squareSize(a, 'det'), 0], floating(a).dtype), 'det')
  x.dispose()
  return record(out, [a], (g) => [g.mul(out.conj()).unsqueeze(-1).unsqueeze(-1).mul(adjoint(inv(a)))])
}

/**
 * Cholesky factorisation of `A [n, n]` in place, one matrix per thread: the lower triangle becomes the factor and the
 * upper triangle zero.
 */
const CHOLESKY = matrixKernel(
  'cholesky',
  { A: 'T' },
  `
  let n = M[2];
  let a = i * n * n;
  for (var j = 0; j < n; j++) {
    var d = treal(A[a + j * n + j]);
    for (var l = 0; l < j; l++) { d -= tabs2(A[a + j * n + l]); }
    let pivot = sqrt(d);
    A[a + j * n + j] = tlift(pivot);
    for (var r = j + 1; r < n; r++) {
      var acc = A[a + r * n + j];
      for (var l = 0; l < j; l++) { acc -= tmul(A[a + r * n + l], tconj(A[a + j * n + l])); }
      A[a + r * n + j] = acc / pivot;
      A[a + j * n + r] = tlift(0.0);
    }
  }`,
)

/**
 * Lower triangular Cholesky factor `L [..., n, n]` with `a = L L^H` of Hermitian positive definite matrices, as
 * `torch.linalg.cholesky`. Only the lower triangle of `a` is used. A matrix that is not positive definite gives NaN and
 * no error. Not differentiable.
 */
export function cholesky(a: Tensor): Tensor {
  const n = squareSize(a, 'cholesky')
  guard('cholesky', a.shape, n ** 3 / 6)
  const out = fresh(floating(a))
  kernel(CHOLESKY, out.dtype, [out], [n], sizeOf(a.shape.slice(0, -2)), n ** 3 / 6)
  return out
}

/**
 * Forward or backward substitution, one matrix per thread: the right hand sides `X [n, k]` are replaced by the
 * solutions of the triangular system with `A [n, n]`.
 */
const TRIANGULAR = matrixKernel(
  'triangular',
  { A: 'T', X: 'T' },
  `
  let n = M[2];
  let k = M[3];
  let upper = M[4] == 1;
  let a = i * n * n;
  let x = i * n * k;
  for (var count = 0; count < n; count++) {
    let r = select(count, n - 1 - count, upper);
    let lo = select(0, r + 1, upper);
    let hi = select(r, n, upper);
    for (var j = 0; j < k; j++) {
      var acc = X[x + r * k + j];
      for (var l = lo; l < hi; l++) { acc -= tmul(A[a + r * n + l], X[x + l * k + j]); }
      X[x + r * k + j] = tdiv(acc, A[a + r * n + r]);
    }
  }`,
)

/**
 * Solution `x [..., n, k]` of `a x = b` for upper or lower triangular `a [..., n, n]`; the other triangle of `a` is
 * ignored. The leading dimensions broadcast. Differentiable in `a` and `b`. As `torch.linalg.solve_triangular`.
 *
 * @param a - Triangular matrices.
 * @param b - Right hand sides `[..., n, k]`.
 * @param upper - Whether `a` is upper triangular.
 */
export function solveTriangular(a: Tensor, b: Tensor, upper: boolean): Tensor {
  const n = squareSize(a, 'solveTriangular')
  const k = b.shape.at(-1)!
  if (b.rank < 2 || b.shape.at(-2) !== n) throw new Error(`solveTriangular: right hand side [${b.shape}] does not fit matrices [${a.shape}]`)
  guard('solveTriangular', a.shape, (n * n * k) / 2)
  const dtype = promote(floating(a).dtype, floating(b).dtype)
  const batch = broadcastShapes(a.shape.slice(0, -2), b.shape.slice(0, -2))
  const matrix = fresh(a, [...batch, n, n], dtype)
  const x = fresh(b, [...batch, n, k], dtype)
  kernel(TRIANGULAR, dtype, [matrix, x], [n, k, Number(upper)], sizeOf(batch), (n * n * k) / 2)
  matrix.dispose()
  return record(x, [a, b], (g) => {
    const gb = solveTriangular(adjoint(a), g, !upper)
    return [where(triangle(n, n, upper), matmul(gb, adjoint(x)).neg(), 0), gb]
  })
}

/**
 * Householder QR factorisation of `W [m, n]` in place, one matrix per thread: `R` is left in the upper triangle of `W`,
 * the factors of the reflections go to `TAU` and the first `k` columns of the orthogonal matrix to `Q [m, k]`.
 */
const QR = matrixKernel(
  'qr',
  { W: 'T', TAU: 'T', Q: 'T' },
  `
  let m = M[2];
  let n = M[3];
  let k = M[4];
  let w = i * m * n;
  let q = i * m * k;
  let t = i * k;
  for (var j = 0; j < k; j++) {
    var rest = 0.0;
    for (var r = j + 1; r < m; r++) { rest += tabs2(W[w + r * n + j]); }
    let alpha = W[w + j * n + j];
    var tau = tlift(0.0);
    if (rest > 0.0 || timag(alpha) != 0.0) {
      let beta = select(-1.0, 1.0, treal(alpha) < 0.0) * sqrt(tabs2(alpha) + rest);
      tau = (tlift(beta) - alpha) / beta;
      let factor = tdiv(tlift(1.0), alpha - tlift(beta));
      for (var r = j + 1; r < m; r++) { W[w + r * n + j] = tmul(factor, W[w + r * n + j]); }
      W[w + j * n + j] = tlift(beta);
      for (var c = j + 1; c < n; c++) {
        var h = W[w + j * n + c];
        for (var r = j + 1; r < m; r++) { h += tmul(tconj(W[w + r * n + j]), W[w + r * n + c]); }
        h = tmul(tconj(tau), h);
        W[w + j * n + c] -= h;
        for (var r = j + 1; r < m; r++) { W[w + r * n + c] -= tmul(h, W[w + r * n + j]); }
      }
    }
    TAU[t + j] = tau;
  }
  for (var e = 0; e < m * k; e++) { Q[q + e] = tlift(f32(e / k == e % k)); }
  for (var j = k - 1; j >= 0; j--) {
    let tau = TAU[t + j];
    for (var c = j; c < k; c++) {
      var h = Q[q + j * k + c];
      for (var r = j + 1; r < m; r++) { h += tmul(tconj(W[w + r * n + j]), Q[q + r * k + c]); }
      h = tmul(tau, h);
      Q[q + j * k + c] -= h;
      for (var r = j + 1; r < m; r++) { Q[q + r * k + c] -= tmul(h, W[w + r * n + j]); }
    }
  }`,
)

/**
 * Reduced QR decomposition `a = Q R` of `a [..., m, n]` with `k = min(m, n)`: `Q [..., m, k]` with orthonormal columns
 * and upper triangular `R [..., k, n]` with real diagonal. As `torch.linalg.qr`.
 *
 * Householder reflections with the conventions of LAPACK. Not differentiable.
 */
export function qr(a: Tensor): [Q: Tensor, R: Tensor] {
  const x = floating(a)
  if (x.rank < 2) throw new Error(`qr needs matrices, got shape [${x.shape}]`)
  const [m, n] = x.shape.slice(-2)
  const k = Math.min(m, n)
  guard('qr', x.shape, 2 * m * k * (n + k))
  const batch = x.shape.slice(0, -2)
  const work = fresh(x)
  const tau = Tensor.empty([...batch, k], x.dtype)
  const q = Tensor.empty([...batch, m, k], x.dtype)
  kernel(QR, x.dtype, [work, tau, q], [m, n, k], sizeOf(batch), 2 * m * k * (n + k))
  const r = where(triangle(k, n, true), work.narrow(-2, 0, k), 0)
  ;[work, tau].forEach((t) => t.dispose())
  return [q, r]
}

/**
 * Cross product of the vectors of size three along `dim`, as `torch.linalg.cross`. The other dimensions broadcast.
 *
 * @param a - First vectors.
 * @param b - Second vectors.
 * @param dim - Dimension of the three components.
 * @throws If the size along `dim` is not three.
 */
export function cross(a: Tensor, b: Tensor, dim = -1): Tensor {
  const [x, y] = broadcastTensors(a, b)
  const d = normalizeDim(dim, x.rank)
  if (x.shape[d] !== 3) throw new Error(`cross needs vectors of size 3 along dim ${dim}, got shape [${x.shape}]`)
  const component = (k: number): Tensor =>
    select(x, d, (k + 1) % 3)
      .mul(select(y, d, (k + 2) % 3))
      .sub(select(x, d, (k + 2) % 3).mul(select(y, d, (k + 1) % 3)))
  return stack([component(0), component(1), component(2)], d)
}

/**
 * Diagonal matrices `[..., n, n]` with the values `x [..., n]` on the diagonal and zeros elsewhere, as
 * `torch.diag_embed`.
 */
export const diagEmbed = (x: Tensor): Tensor => x.unsqueeze(-1).mul(eye(x.shape.at(-1)!, x.dtype))

/**
 * The main diagonals `[..., min(m, n)]` of the matrices `x [..., m, n]`, as a view. As
 * `torch.diagonal(x, dim1=-2, dim2=-1)`.
 */
export function diagonal(x: Tensor): Tensor {
  if (x.rank < 2) throw new Error(`diagonal needs matrices, got shape [${x.shape}]`)
  const [m, n] = x.shape.slice(-2)
  const k = Math.min(m, n)
  const out = x.view([...x.shape.slice(0, -2), k], [...x.strides.slice(0, -2), x.strides.at(-2)! + x.strides.at(-1)!], x.offset)
  return record(out, [x], (g) => [pad(diagEmbed(g), [[0, m - k], [0, n - k]])], [])
}
