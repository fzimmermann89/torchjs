/** Element-wise operations with broadcasting. */
import { kernelHead, run } from '../backend/device.ts'
import { Complex, complex, isComplex, isFloating, promote, scalarDType, toComplex, toReal, wgslCast, wgslType } from './dtype.ts'
import type { DType } from './dtype.ts'
import { MAX_RANK, Tensor, contiguousStrides, record } from './tensor.ts'
import type { Cotangent, Operand, Shape } from './tensor.ts'

/**
 * WGSL functions that the kernels share.
 *
 * Complex numbers are `vec2<f32>` (re, im): `cmul`, `cconj`, `cdiv`, `cexp`, `clog`, `csqrt` (principal root), `cpow`,
 * `csgn`, `csin`, `ccos`. For real numbers: `fpow` (also for negative bases with integer exponents), `ferf` (the
 * approximation 7.1.26 of Abramowitz and Stegun, absolute error below `1.5e-7`), `fexpm1`, `flog1p`, `fsinc`, the tests
 * `nonfinite` and `fnan` on the bits of a float, `fmax` and `fmin` that return a NaN operand, and the integer
 * `ifloordiv` that rounds down.
 */
export const PRELUDE = `
const PI = 3.141592653589793;
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn cconj(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x, -a.y); }
fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  // scaled by the larger part of b, as its square may leave the range of f32
  let s = max(abs(b.x), abs(b.y));
  let c = b / s;
  return vec2<f32>(a.x * c.x + a.y * c.y, a.y * c.x - a.x * c.y) / (s * dot(c, c));
}
fn cexp(a: vec2<f32>) -> vec2<f32> { return exp(a.x) * vec2<f32>(cos(a.y), sin(a.y)); }
fn clog(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(log(length(a)), atan2(a.y, a.x)); }
fn csqrt(a: vec2<f32>) -> vec2<f32> {
  let s = sqrt(0.5 * (length(a) + abs(a.x)));
  if (s == 0.0) { return vec2<f32>(0.0); }
  let t = 0.5 * a.y / s;
  if (a.x >= 0.0) { return vec2<f32>(s, t); }
  return vec2<f32>(abs(t), select(s, -s, a.y < 0.0));
}
fn cpow(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  if (dot(a, a) == 0.0) { return vec2<f32>(f32(dot(b, b) == 0.0), 0.0); }
  return cexp(cmul(b, clog(a)));
}
fn csgn(a: vec2<f32>) -> vec2<f32> { let r = length(a); if (r == 0.0) { return a; } return a / r; }
fn csin(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(sin(a.x) * cosh(a.y), cos(a.x) * sinh(a.y)); }
fn ccos(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(cos(a.x) * cosh(a.y), -sin(a.x) * sinh(a.y)); }
fn fpow(a: f32, b: f32) -> f32 {
  if (a >= 0.0) { return pow(a, b); }
  if (b != round(b)) { return sqrt(a); }
  return pow(-a, b) * (1.0 - 2.0 * abs(b - 2.0 * trunc(b / 2.0)));
}
fn ferf(x: f32) -> f32 {
  let t = 1.0 / (1.0 + 0.3275911 * abs(x));
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
  return sign(x) * y;
}
// series for small arguments, where exp and log of a GPU lose the digits after the leading 1
fn fexpm1(x: f32) -> f32 {
  if (abs(x) >= 0.25) { return exp(x) - 1.0; }
  return x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0 * (1.0 + x / 6.0 * (1.0 + x / 7.0))))));
}
fn flog1p(x: f32) -> f32 {
  if (abs(x) >= 0.25) { return log(1.0 + x); }
  let s = x / (2.0 + x);
  let q = s * s;
  return 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (1.0 / 5.0 + q * (1.0 / 7.0 + q / 9.0))));
}
fn fsinc(x: f32) -> f32 { if (x == 0.0) { return 1.0; } return sin(PI * x) / (PI * x); }
fn nonfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
fn fnan(x: f32) -> bool { return nonfinite(x) && (bitcast<u32>(x) & 0x007fffffu) != 0u; }
// max and min of WGSL may drop a NaN, these return it as PyTorch does
fn fmax(a: f32, b: f32) -> f32 { if (fnan(a)) { return a; } if (fnan(b)) { return b; } return max(a, b); }
fn fmin(a: f32, b: f32) -> f32 { if (fnan(a)) { return a; } if (fnan(b)) { return b; } return min(a, b); }
// rounded down. Division by zero gives zero, where WebAssembly would trap
fn ifloordiv(a: i32, b: i32) -> i32 {
  if (b == 0 || b == -1) { return a * b; }
  return a / b - i32(a % b != 0 && (a ^ b) < 0);
}
`

/** WGSL of a result: one expression for all dtypes, or one per dtype the operation is defined for. */
type Expression = string | Partial<Record<DType, string>>

/** Definition of an element-wise kernel: its WGSL, the dtypes it computes with and its derivative. */
export interface MapSpec {
  /** WGSL for the result in terms of the inputs `a`, `b`, `c`, by dtype of the inputs. */
  expr: Expression
  /** Dtype the inputs are converted to, from the promoted dtype of all inputs. */
  domain?: (dtype: DType) => DType
  /** Dtype of each input in the kernel, if they differ. */
  inputs?: (dtype: DType) => DType[]
  /** Dtype of the result from the dtype of the inputs. */
  out?: (dtype: DType) => DType
  /**
   * Cotangents of the inputs for the cotangent `grad` of the result `out`. Without it the operation is not
   * differentiable and its result is a constant for autograd.
   */
  vjp?: (grad: Tensor, out: Tensor, ...inputs: Operand[]) => Cotangent[]
  /** What the vjp reads the values of, by default the inputs and the result. The rest can be freed before it runs. */
  reads?: 'nothing' | 'result' | 'inputs'
}

/** Domain of operations on real or complex floats: integers and booleans are computed as `float32`. */
const float = (dtype: DType): DType => (isFloating(dtype) ? dtype : 'float32')
/** Domain of arithmetic: booleans are computed as `int32`. */
const numeric = (dtype: DType): DType => (dtype === 'bool' ? 'int32' : dtype)
/** Domain of operations that are only defined for real floats: `float32`, and an error for complex tensors. */
const real = (dtype: DType): DType => {
  if (isComplex(dtype)) throw new Error('Not defined for complex tensors')
  return 'float32'
}
/** The dtype of an order, which complex numbers do not have. */
const ordered = (dtype: DType): DType => {
  if (isComplex(dtype)) throw new Error('Not defined for complex tensors')
  return numeric(dtype)
}
/** Domain or result of logical operations. */
const bool = (): DType => 'bool'
/** The imaginary unit. */
const I = complex(0, 1)

/** The element-wise kernels. The CPU backend generates its kernels from the same table. */
export const specs: Record<string, MapSpec> = {
  copy: { expr: 'a', vjp: (g) => [g], reads: 'nothing' },
  add: { expr: 'a + b', domain: numeric, vjp: (g) => [g, g], reads: 'nothing' },
  sub: { expr: 'a - b', domain: numeric, vjp: (g) => [g, () => neg(g)], reads: 'nothing' },
  mul: {
    expr: { complex64: 'cmul(a, b)', float32: 'a * b', int32: 'a * b' },
    domain: numeric,
    vjp: (g, _out, a, b) => [() => mulConj(g, b), () => mulConj(g, a)],
    reads: 'inputs',
  },
  mulConj: {
    expr: { complex64: 'cmul(a, cconj(b))', float32: 'a * b', int32: 'a * b' },
    domain: numeric,
    vjp: (g, _out, a, b) => [() => mul(g, b), () => mulConj(a, g)],
    reads: 'inputs',
  },
  div: {
    expr: { complex64: 'cdiv(a, b)', float32: 'a / b' },
    domain: float,
    vjp: (g, out, _a, b) => [() => divConj(g, b), () => neg(mulConj(g, div(out, b)))],
  },
  divConj: {
    expr: { complex64: 'cdiv(a, cconj(b))', float32: 'a / b' },
    domain: float,
    vjp: (g, out, _a, b) => [() => div(g, b), () => neg(mulConj(divConj(out, b), g))],
  },
  floorDivide: { expr: { float32: 'floor(a / b)', int32: 'ifloordiv(a, b)' }, domain: numeric },
  remainder: { expr: { float32: 'a - floor(a / b) * b', int32: 'a - ifloordiv(a, b) * b' }, domain: numeric },
  pow: {
    expr: { complex64: 'cpow(a, b)', float32: 'fpow(a, b)' },
    domain: float,
    vjp: (g, out, a, b) => [() => mulConj(g, mul(b, pow(a, sub(b, 1)))), () => mulConj(g, mul(out, log(a)))],
  },
  maximum: {
    expr: { float32: 'fmax(a, b)', int32: 'max(a, b)' },
    domain: ordered,
    vjp: (g, _out, a, b) => [() => where(ge(a, b), g, 0), () => where(ge(a, b), 0, g)],
    reads: 'inputs',
  },
  minimum: {
    expr: { float32: 'fmin(a, b)', int32: 'min(a, b)' },
    domain: ordered,
    vjp: (g, _out, a, b) => [() => where(le(a, b), g, 0), () => where(le(a, b), 0, g)],
    reads: 'inputs',
  },
  atan2: {
    expr: 'atan2(a, b)',
    domain: real,
    vjp: (g, _out, a, b) => {
      const scaled = div(g, add(square(a), square(b)))
      return [() => mul(scaled, b), () => neg(mul(scaled, a))]
    },
    reads: 'inputs',
  },
  eq: { expr: { complex64: 'u32(all(a == b))', float32: 'u32(a == b)', int32: 'u32(a == b)' }, domain: numeric, out: bool },
  ne: { expr: { complex64: 'u32(any(a != b))', float32: 'u32(a != b)', int32: 'u32(a != b)' }, domain: numeric, out: bool },
  lt: { expr: 'u32(a < b)', domain: ordered, out: bool },
  le: { expr: 'u32(a <= b)', domain: ordered, out: bool },
  logicalAnd: { expr: 'a & b', domain: bool },
  logicalOr: { expr: 'a | b', domain: bool },
  logicalNot: { expr: '1u - a', domain: bool },
  complexFrom: {
    expr: 'vec2<f32>(a, b)',
    domain: () => 'float32',
    out: () => 'complex64',
    vjp: (g) => [() => realPart(g), () => imagPart(g)],
    reads: 'nothing',
  },
  polar: {
    expr: 'a * vec2<f32>(cos(b), sin(b))',
    domain: () => 'float32',
    out: () => 'complex64',
    vjp: (g, out, _abs, angle) => [() => realPart(mulConj(g, polar(1, angle))), () => imagPart(mulConj(g, out))],
  },
  where: {
    expr: { complex64: 'select(c, b, a != 0u)', float32: 'select(c, b, a != 0u)', int32: 'select(c, b, a != 0u)', bool: 'select(c, b, a != 0u)' },
    inputs: (dtype) => ['bool', dtype, dtype],
    vjp: (g, _out, condition) => [null, () => where(condition, g, 0), () => where(condition, 0, g)],
    reads: 'inputs',
  },
  clamp: {
    expr: { float32: 'fmin(fmax(a, b), c)', int32: 'clamp(a, b, c)' },
    domain: ordered,
    vjp: (g, _out, a, low, high) => [where(logicalAnd(ge(a, low), le(a, high)), g, 0), null, null],
    reads: 'inputs',
  },
  neg: { expr: '-a', domain: numeric, vjp: (g) => [neg(g)], reads: 'nothing' },
  abs: {
    expr: { complex64: 'length(a)', float32: 'abs(a)', int32: 'abs(a)' },
    domain: numeric,
    out: toReal,
    vjp: (g, _out, a) => [mul(g, sgn(a))],
    reads: 'inputs',
  },
  conj: { expr: { complex64: 'cconj(a)', float32: 'a', int32: 'a', bool: 'a' }, vjp: (g) => [conj(g)], reads: 'nothing' },
  real: { expr: { complex64: 'a.x', float32: 'a', int32: 'a' }, domain: numeric, out: toReal, vjp: (g) => [g], reads: 'nothing' },
  imag: {
    expr: { complex64: 'a.y', float32: '0.0', int32: '0' },
    domain: numeric,
    out: toReal,
    vjp: (g, _out, a) => [isComplex((a as Tensor).dtype) ? mul(g, I) : null],
    reads: 'nothing',
  },
  angle: {
    expr: { complex64: 'atan2(a.y, a.x)', float32: 'select(0.0, PI, a < 0.0)' },
    domain: float,
    out: toReal,
    vjp: (g, _out, a) => [isComplex((a as Tensor).dtype) ? mul(mul(g, I), div(a, square(abs(a)))) : null],
    reads: 'inputs',
  },
  sgn: {
    expr: { complex64: 'csgn(a)', float32: 'sign(a)', int32: 'sign(a)' },
    domain: numeric,
  },
  exp: { expr: { complex64: 'cexp(a)', float32: 'exp(a)' }, domain: float, vjp: (g, out) => [mulConj(g, out)], reads: 'result' },
  expm1: { expr: 'fexpm1(a)', domain: real, vjp: (g, out) => [mul(g, add(out, 1))], reads: 'result' },
  log: { expr: { complex64: 'clog(a)', float32: 'log(a)' }, domain: float, vjp: (g, _out, a) => [divConj(g, a)], reads: 'inputs' },
  log1p: { expr: 'flog1p(a)', domain: real, vjp: (g, _out, a) => [div(g, add(a, 1))], reads: 'inputs' },
  sqrt: {
    expr: { complex64: 'csqrt(a)', float32: 'sqrt(a)' },
    domain: float,
    vjp: (g, out) => [div(g, mul(conj(out), 2))],
    reads: 'result',
  },
  square: {
    expr: { complex64: 'cmul(a, a)', float32: 'a * a', int32: 'a * a' },
    domain: numeric,
    vjp: (g, _out, a) => [mul(mulConj(g, a), 2)],
    reads: 'inputs',
  },
  reciprocal: {
    expr: { complex64: 'cdiv(vec2<f32>(1.0, 0.0), a)', float32: '1.0 / a' },
    domain: float,
    vjp: (g, out) => [neg(mulConj(g, square(out)))],
    reads: 'result',
  },
  sin: { expr: { complex64: 'csin(a)', float32: 'sin(a)' }, domain: float, vjp: (g, _out, a) => [mulConj(g, cos(a))], reads: 'inputs' },
  cos: { expr: { complex64: 'ccos(a)', float32: 'cos(a)' }, domain: float, vjp: (g, _out, a) => [neg(mulConj(g, sin(a)))], reads: 'inputs' },
  tan: { expr: 'tan(a)', domain: real, vjp: (g, out) => [mul(g, add(square(out), 1))], reads: 'result' },
  asin: { expr: 'asin(a)', domain: real, vjp: (g, _out, a) => [div(g, sqrt(sub(1, square(a))))], reads: 'inputs' },
  acos: { expr: 'acos(a)', domain: real, vjp: (g, _out, a) => [neg(div(g, sqrt(sub(1, square(a)))))], reads: 'inputs' },
  atan: { expr: 'atan(a)', domain: real, vjp: (g, _out, a) => [div(g, add(square(a), 1))], reads: 'inputs' },
  sinh: { expr: 'sinh(a)', domain: real, vjp: (g, _out, a) => [mul(g, cosh(a))], reads: 'inputs' },
  cosh: { expr: 'cosh(a)', domain: real, vjp: (g, _out, a) => [mul(g, sinh(a))], reads: 'inputs' },
  tanh: { expr: 'tanh(a)', domain: real, vjp: (g, out) => [mul(g, sub(1, square(out)))], reads: 'result' },
  sigmoid: { expr: '1.0 / (1.0 + exp(-a))', domain: real, vjp: (g, out) => [mul(g, mul(out, sub(1, out)))], reads: 'result' },
  relu: { expr: { float32: 'fmax(a, 0.0)', int32: 'max(a, 0)' }, domain: numeric, vjp: (g, _out, a) => [where(gt(a, 0), g, 0)], reads: 'inputs' },
  erf: {
    expr: 'ferf(a)',
    domain: real,
    vjp: (g, _out, a) => [mul(g, mul(exp(neg(square(a))), 2 / Math.sqrt(Math.PI)))],
    reads: 'inputs',
  },
  sinc: {
    expr: 'fsinc(a)',
    domain: real,
    vjp: (g, out, a) => [mul(g, where(eq(a, 0), 0, div(sub(cos(mul(a, Math.PI)), out), a)))],
  },
  floor: { expr: { float32: 'floor(a)', int32: 'a' }, domain: numeric },
  ceil: { expr: { float32: 'ceil(a)', int32: 'a' }, domain: numeric },
  round: { expr: { float32: 'round(a)', int32: 'a' }, domain: numeric },
  isFinite: { expr: { complex64: 'u32(!(nonfinite(a.x) || nonfinite(a.y)))', float32: 'u32(!nonfinite(a))' }, domain: float, out: bool },
  isNaN: { expr: { complex64: 'u32(fnan(a.x) || fnan(a.y))', float32: 'u32(fnan(a))' }, domain: float, out: bool },
}

/** Shape that all `shapes` broadcast to. */
export function broadcastShapes(...shapes: Shape[]): number[] {
  const rank = Math.max(0, ...shapes.map((s) => s.length))
  const out = new Array<number>(rank).fill(1)
  for (const shape of shapes) {
    shape.forEach((n, d) => {
      const o = rank - shape.length + d
      if (n !== 1 && out[o] !== 1 && out[o] !== n) {
        throw new Error(`Shapes ${shapes.map((s) => `[${s}]`).join(', ')} cannot be broadcast`)
      }
      if (n !== 1) out[o] = n
    })
  }
  return out
}

/** Strides for reading a tensor as if it had the broadcast shape `shape`. */
export function broadcastStrides(x: Tensor, shape: Shape): number[] {
  const lead = shape.length - x.rank
  return shape.map((_, d) => (d < lead || x.shape[d - lead] === 1 ? 0 : x.strides[d - lead]))
}

/** Names of the inputs in the WGSL of a kernel. */
const NAMES = ['a', 'b', 'c', 'd']

/** WGSL statements that set `p0, p1, ...` to the element positions of strided inputs for the output element `i`. */
export function stridedPositions(count: number, base: number): string {
  const each = (f: (k: number) => string): string => Array.from({ length: count }, (_, k) => f(k)).join(' ')
  const slot = MAX_RANK + 1
  return `
  ${each((k) => `var p${k} = M[${base + slot * k}];`)}
  if (M[3] == 1) { ${each((k) => `p${k} += i;`)} } else {
    var rem = i;
    for (var d = M[2] - 1; d >= 0; d--) {
      let c = rem % M[4 + d];
      rem = rem / M[4 + d];
      ${each((k) => `p${k} += c * M[${base + slot * k + 1} + d];`)}
    }
  }`
}

/**
 * Index of the first input slot in the meta buffer of kernels with strided inputs.
 *
 * The buffer holds the two entries of `run`, the rank at index 2, a flag at index 3 that is one if all inputs are dense
 * in the output shape, and the output shape in the next `MAX_RANK` entries. Each input then has a slot of
 * `MAX_RANK + 1` entries: its offset and its strides in the output shape.
 */
export const META_INPUTS = 4 + MAX_RANK

/**
 * Meta buffer of a kernel with strided inputs, in the layout described at `META_INPUTS`.
 *
 * @param shape - Shape of the output, which the inputs are broadcast to.
 * @param inputs - The inputs in the order of their slots. A scalar takes a slot too: real and imaginary part as the
 *   bits of two `float32`, and the real part again as an integer.
 * @param extra - Number of entries to append for the parameters of the kernel.
 * @returns The buffer, whose first two entries `run` fills in.
 */
export function stridedMeta(shape: Shape, inputs: (Tensor | Complex)[], extra = 0): Int32Array {
  const slot = MAX_RANK + 1
  const meta = new Int32Array(META_INPUTS + slot * inputs.length + extra)
  const floats = new Float32Array(meta.buffer)
  const natural = contiguousStrides(shape)
  meta[2] = shape.length
  meta[3] = 1
  meta.set(shape, 4)
  inputs.forEach((x, k) => {
    const base = META_INPUTS + slot * k
    if (x instanceof Complex) {
      floats[base] = x.re
      floats[base + 1] = x.im
      // as an integer too, which float32 only holds up to 2^24
      meta[base + 2] = x.re
      return
    }
    const strides = broadcastStrides(x, shape)
    meta[base] = x.offset
    meta.set(strides, base + 1)
    if (!strides.every((s, d) => shape[d] === 1 || s === natural[d])) meta[3] = 0
  })
  return meta
}

/**
 * Apply the element-wise kernel `name` to broadcast inputs.
 *
 * The inputs are promoted to a common dtype (see `promote` and `scalarDType`), which the kernel may widen, e.g. to
 * `float32` for a division. The shapes broadcast as in NumPy and PyTorch. If the kernel has a derivative, the operation
 * is recorded for differentiation.
 *
 * @param name - Key of the kernel in `specs`.
 * @param args - Inputs in the order `a`, `b`, `c` of the kernel.
 * @returns A new contiguous tensor of the broadcast shape.
 * @throws If the kernel is not defined for the dtype, or if the shapes do not broadcast.
 */
export function map(name: string, ...args: Operand[]): Tensor {
  const spec = specs[name]
  const tensors = args.filter((x) => x instanceof Tensor) as Tensor[]
  const stored = args.map((x) => (x instanceof Tensor ? x.dtype : scalarDType(x)))
  const promoted = promote(...(spec.inputs ? stored.slice(1) : stored))
  const domain = (spec.domain ?? ((d) => d))(promoted)
  const types = spec.inputs ? spec.inputs(domain) : args.map(() => domain)
  const outType = (spec.out ?? ((d) => d))(domain)
  const expr = typeof spec.expr === 'string' ? spec.expr : spec.expr[domain]
  if (expr === undefined) throw new Error(`${name} is not defined for ${domain}`)
  const shape = broadcastShapes(...tensors.map((x) => x.shape))
  const out = Tensor.empty(shape, outType)
  const isTensor = args.map((x) => x instanceof Tensor)
  const binding = args.map((_, k) => 1 + isTensor.slice(0, k).filter(Boolean).length)
  const slot = MAX_RANK + 1
  const wgsl = (): string => {
    const buffers = args.map((_, k) => `@group(0) @binding(${binding[k]}) var<storage, read> A${k}: array<${wgslType(stored[k])}>;`)
    const loads = args.map((_, k) => {
      const base = META_INPUTS + slot * k
      let value = wgslCast(`bitcast<f32>(M[${base}])`, 'float32', types[k])
      if (isTensor[k]) value = wgslCast(`A${k}[p${k}]`, stored[k], types[k])
      else if (types[k] === 'int32') value = `M[${base + 2}]`
      else if (types[k] === 'complex64') value = `vec2<f32>(bitcast<f32>(M[${base}]), bitcast<f32>(M[${base + 1}]))`
      return `let ${NAMES[k]} = ${value};`
    })
    return `${PRELUDE}
${kernelHead(`${buffers.filter((_, k) => isTensor[k]).join('\n')}
@group(0) @binding(${tensors.length + 1}) var<storage, read_write> O: array<${wgslType(outType)}>;`)}
  ${stridedPositions(args.length, META_INPUTS)}
  ${loads.join('\n  ')}
  O[i] = ${expr};
}`
  }
  run(
    `map:${name}:${stored}:${isTensor}:${types}`,
    wgsl,
    stridedMeta(
      shape,
      args.map((x) => (x instanceof Tensor ? x : toComplex(x))),
    ),
    [...tensors.map((x) => ({ buffer: x.storage.buffer })), { buffer: out.storage.buffer, write: true }],
    out.size,
  )
  if (spec.vjp) {
    const reads = { nothing: [], result: [out], inputs: tensors, all: [out, ...tensors] }[spec.reads ?? 'all']
    record(out, args, (grad) => spec.vjp!(grad, out, ...args), reads)
  }
  return out
}

/** The function of one argument that applies kernel `name`. */
const unary = (name: string) => (x: Operand) => map(name, x)
/** The function of two arguments that applies kernel `name`. */
const binary = (name: string) => (a: Operand, b: Operand) => map(name, a, b)

/** Element-wise `a + b` with broadcasting and type promotion. Booleans are added as `int32`. */
export const add = binary('add')
/** Element-wise `a - b` with broadcasting and type promotion. Booleans are subtracted as `int32`. */
export const sub = binary('sub')
/** Element-wise `a * b` with broadcasting and type promotion. Booleans are multiplied as `int32`. */
export const mul = binary('mul')
/** Element-wise true division `a / b` with broadcasting. Integers and booleans are divided as `float32`. */
export const div = binary('div')
/** Element-wise `a * conj(b)`, in one kernel. For real tensors the same as `mul`. */
export const mulConj = binary('mulConj')
/** Element-wise `a / conj(b)`, in one kernel. For real tensors the same as `div`. */
export const divConj = binary('divConj')
/**
 * Element-wise `floor(a / b)`, as `torch.floor_divide`.
 *
 * Integers stay integers and are rounded towards negative infinity; an integer division by zero gives zero. Not defined
 * for complex tensors and not differentiable.
 */
export const floorDivide = binary('floorDivide')
/**
 * Element-wise remainder `a - floor(a / b) * b` with the sign of the divisor, as `torch.remainder` and the `%` of
 * Python.
 *
 * The integer remainder of a division by zero is `a`. Not defined for complex tensors and not differentiable.
 */
export const remainder = binary('remainder')
/**
 * Element-wise maximum of two real operands. A NaN in either operand gives NaN. Where both are equal, the gradient goes
 * to `a`.
 *
 * @throws For complex tensors.
 */
export const maximum = binary('maximum')
/**
 * Element-wise minimum of two real operands. A NaN in either operand gives NaN. Where both are equal, the gradient goes
 * to `a`.
 *
 * @throws For complex tensors.
 */
export const minimum = binary('minimum')
/**
 * Element-wise angle in rad of the points with ordinate `a` and abscissa `b`, in `(-pi, pi]`. Computed in `float32`.
 *
 * @throws For complex tensors.
 */
export const atan2 = binary('atan2')
/** Element-wise `a == b` as `bool`. Complex values are equal if both parts are. */
export const eq = binary('eq')
/** Element-wise `a != b` as `bool`. */
export const ne = binary('ne')
/** Element-wise `a < b` as `bool`. Not defined for complex tensors. */
export const lt = binary('lt')
/** Element-wise `a <= b` as `bool`. Not defined for complex tensors. */
export const le = binary('le')
/** Element-wise `a > b` as `bool`. Not defined for complex tensors. */
export const gt = (a: Operand, b: Operand): Tensor => lt(b, a)
/** Element-wise `a >= b` as `bool`. Not defined for complex tensors. */
export const ge = (a: Operand, b: Operand): Tensor => le(b, a)
/** Element-wise logical and, as `bool`. Operands of other dtypes are true where they are not zero. */
export const logicalAnd = binary('logicalAnd')
/** Element-wise logical or, as `bool`. Operands of other dtypes are true where they are not zero. */
export const logicalOr = binary('logicalOr')
/**
 * Complex tensor `a + i b` from real part `a` and imaginary part `b`, as `torch.complex`. Both are used as `float32`.
 */
export const complexFrom = binary('complexFrom')
/**
 * Complex tensor `a exp(i b)` from magnitude `a` and phase `b` in rad, as `torch.polar`. Both are used as `float32`.
 */
export const polar = binary('polar')

/** Element-wise `-x`. Booleans are negated as `int32`. */
export const neg = unary('neg')
/** Element-wise absolute value. The magnitude of complex values, as `float32`. The gradient at zero is zero. */
export const abs = unary('abs')
/**
 * Element-wise sign: -1, 0 or 1 for real values and `x / |x|`, or zero at zero, for complex ones, as `torch.sgn`. Not
 * differentiable.
 */
export const sgn = unary('sgn')
/** Element-wise exponential `e^x` of real or complex values. Integers are computed as `float32`. */
export const exp = unary('exp')
/** Element-wise `exp(x) - 1`, accurate for small `x`. Only for real values. */
export const expm1 = unary('expm1')
/** Element-wise natural logarithm, for complex values the principal branch. Integers are computed as `float32`. */
export const log = unary('log')
/** Element-wise `log(1 + x)`, accurate for small `x`. Only for real values. */
export const log1p = unary('log1p')
/** Element-wise square root, for complex values the principal root. Negative real values give NaN. */
export const sqrt = unary('sqrt')
/** Element-wise `x * x`, without conjugation for complex values. Integers stay integers. */
export const square = unary('square')
/** Element-wise `1 / x`. Integers are computed as `float32`. */
export const reciprocal = unary('reciprocal')
/** Element-wise sine of real or complex values in rad. */
export const sin = unary('sin')
/** Element-wise cosine of real or complex values in rad. */
export const cos = unary('cos')
/** Element-wise tangent of real values in rad. */
export const tan = unary('tan')
/** Element-wise inverse sine of real values, in rad. */
export const asin = unary('asin')
/** Element-wise inverse cosine of real values, in rad. */
export const acos = unary('acos')
/** Element-wise inverse tangent of real values, in rad. */
export const atan = unary('atan')
/** Element-wise hyperbolic sine of real values. */
export const sinh = unary('sinh')
/** Element-wise hyperbolic cosine of real values. */
export const cosh = unary('cosh')
/** Element-wise hyperbolic tangent of real values. */
export const tanh = unary('tanh')
/** Element-wise logistic function `1 / (1 + exp(-x))` of real values. */
export const sigmoid = unary('sigmoid')
/** Element-wise `max(x, 0)`. Not defined for complex tensors. The gradient at zero is zero. */
export const relu = unary('relu')
/**
 * Element-wise error function `2 / sqrt(pi) * integral_0^x exp(-t^2) dt` of real values, by an approximation with an
 * absolute error below `1.5e-7`.
 */
export const erf = unary('erf')
/** Element-wise normalised sinc `sin(pi x) / (pi x)` of real values, one at zero, as `torch.sinc`. */
export const sinc = unary('sinc')
/** Element-wise largest integer not above `x`. The dtype is kept; integers are unchanged. Not differentiable. */
export const floor = unary('floor')
/** Element-wise smallest integer not below `x`. The dtype is kept; integers are unchanged. Not differentiable. */
export const ceil = unary('ceil')
/**
 * Element-wise nearest integer, with halves rounded to the even one as in PyTorch. The dtype is kept. Not
 * differentiable.
 */
export const round = unary('round')
/** Whether each element is neither infinite nor NaN, as `bool`. For complex values both parts are tested. */
export const isFinite = unary('isFinite')
/** Whether each element is NaN, as `bool`. For complex values, whether either part is. */
export const isNaN = unary('isNaN')
/** Element-wise logical negation, as `bool`. Operands of other dtypes are true where they are not zero. */
export const logicalNot = unary('logicalNot')
/**
 * Element-wise phase in rad, as `float32`: `atan2(im, re)` for complex values, `pi` for negative real values and zero
 * for the other real values.
 */
export const angle = unary('angle')
/** Real part, as `float32` for a complex tensor. A real tensor is returned as it is. */
export const realPart = (x: Tensor): Tensor => (isComplex(x.dtype) ? map('real', x) : x)
/** Imaginary part, as `float32` for a complex tensor. For a real tensor zeros of its dtype. */
export const imagPart = unary('imag')

/** Complex conjugate. Real tensors and scalars are returned as they are, not as a copy. */
export function conj<T extends Operand>(x: T): T {
  if (x instanceof Complex) return x.conj() as T
  if (x instanceof Tensor && isComplex(x.dtype)) return map('conj', x) as T
  return x
}

/**
 * Element-wise power `x ^ exponent` with broadcasting.
 *
 * Computed in `float32` or `complex64`, also for integers, except that the exponent `2` of a tensor is `square` and
 * keeps its dtype. A negative real base gives NaN unless the exponent is an integer. For complex operands the principal
 * value `exp(exponent * log(x))`, with `0 ^ 0 = 1`.
 *
 * @param x - Base.
 * @param exponent - Exponent.
 */
export function pow(x: Operand, exponent: Operand): Tensor {
  if (exponent === 2 && x instanceof Tensor) return square(x)
  return map('pow', x, exponent)
}

/**
 * Element-wise selection `condition ? a : b` with broadcasting, as `torch.where` with three arguments.
 *
 * @param condition - Selects `a` where it is true or, for other dtypes than `bool`, not zero.
 * @param a - Values where the condition holds.
 * @param b - Values elsewhere. `a` and `b` are promoted to a common dtype.
 * @returns The selected values. The gradient goes to the selected operand.
 */
export const where = (condition: Operand, a: Operand, b: Operand): Tensor => map('where', condition, a, b)
/**
 * Limit the values of a real tensor to `[min, max]`, as `torch.clamp`.
 *
 * A NaN stays NaN. The dtype is kept, so the bounds of an integer tensor should be integers. The gradient is one for
 * elements inside of the bounds, including those on a bound, and zero outside.
 *
 * @param x - Real tensor.
 * @param min - Lower bound, none if omitted.
 * @param max - Upper bound, none if omitted.
 * @throws For complex tensors.
 */
export function clamp(x: Tensor, min?: number, max?: number): Tensor {
  if (isFloating(x.dtype)) return map('clamp', x, min ?? -Infinity, max ?? Infinity)
  // an omitted bound must not turn integers into floats
  const low = min === undefined ? x : maximum(x, min)
  return max === undefined ? low : minimum(low, max)
}

/** Names of the cast kernels that were added to `specs`, by target dtype. */
const castSpecs = new Map<DType, string>()

/**
 * Convert to `dtype`.
 *
 * Complex to real keeps the real part, float to integer truncates towards zero and any dtype to `bool` is true where
 * the value is not zero. A tensor that has the dtype already is returned as it is.
 * Differentiable if `dtype` is `float32` or `complex64`.
 *
 * @param x - Tensor to convert.
 * @param dtype - Target dtype.
 */
export function cast(x: Tensor, dtype: DType): Tensor {
  if (x.dtype === dtype) return x
  if (isComplex(x.dtype) && dtype === 'bool') return ne(x, 0)
  let name = castSpecs.get(dtype)
  if (!name) {
    name = `cast:${dtype}`
    specs[name] = {
      expr: Object.fromEntries((['bool', 'int32', 'float32', 'complex64'] as DType[]).map((from) => [from, wgslCast('a', from, dtype)])),
      out: () => dtype,
      vjp: isFloating(dtype) ? (g) => [g] : undefined,
      reads: 'nothing',
    }
    castSpecs.set(dtype, name)
  }
  return map(name, x)
}

/** Copy into a new tensor that is contiguous in memory. Differentiable. */
export const copy = unary('copy')
/** `x` itself if it is contiguous in memory, a contiguous copy otherwise. See `Tensor.isContiguous`. */
export const contiguous = (x: Tensor): Tensor => (x.isContiguous ? x : copy(x))
