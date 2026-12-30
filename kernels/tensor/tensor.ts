import { acquire, download, release, upload } from '../backend/device.ts'
import type { Buffer } from '../backend/device.ts'
import { Complex, bytesOf, isComplex } from './dtype.ts'
import type { DType, Scalar } from './dtype.ts'
import * as fourier from './fft.ts'
import * as gather from './gather.ts'
import * as map from './map.ts'
import { rearrange } from './rearrange.ts'
import * as reduce from './reduce.ts'
import * as views from './views.ts'

/** Largest number of dimensions a kernel can address. */
export const MAX_RANK = 12

/** Sizes of the dimensions of a tensor, outermost first. The empty shape is a scalar. */
export type Shape = readonly number[]

/** Number of elements of a tensor of `shape`: the product of its sizes, one for the empty shape. */
export const sizeOf = (shape: Shape): number => shape.reduce((a, b) => a * b, 1)

/**
 * Strides of a tensor of `shape` that is stored densely in C order, i.e. with the last dimension varying fastest.
 *
 * @param shape - Shape of the tensor.
 * @returns For each dimension the distance, in elements, between neighbours along it: the product of the sizes of the
 *   later dimensions.
 */
export function contiguousStrides(shape: Shape): number[] {
  const strides = new Array<number>(shape.length)
  let stride = 1
  for (let d = shape.length - 1; d >= 0; d--) {
    strides[d] = stride
    stride *= shape[d]
  }
  return strides
}

/**
 * Reference counted memory of the backend shared by a tensor and its views.
 *
 * Every tensor retains its storage on creation and frees it on disposal. The memory goes back when the last tensor
 * using it is gone.
 */
export class Storage {
  /** The memory: a buffer of the WebGPU device or a block of the CPU backend. */
  readonly buffer: Buffer
  /** Gives the buffer back when no tensor uses it any more: to the pool of the backend, or to the library that owns it. */
  private readonly release: () => void
  /** Number of tensors and pending reads that use the memory. */
  refs = 0
  /**
   * @param buffer - Memory holding the elements.
   * @param free - Called when the count drops to zero. By default the buffer returns to the pool of the backend.
   */
  constructor(buffer: Buffer, free = (): void => release(buffer)) {
    this.buffer = buffer
    this.release = free
  }
  /** Count one more user. Returns the storage itself. */
  retain(): this {
    this.refs++
    return this
  }
  /** Count one user less and give the memory back when none is left. */
  free(): void {
    if (--this.refs === 0) this.release()
  }
}

/** Frees the storage of tensors that are garbage collected without having been disposed. */
const finalizer = new FinalizationRegistry<Storage>((storage) => storage.free())
/** The scopes of the synchronous code that is running, innermost last. It is empty whenever code awaits. */
const scopes: Set<Tensor>[] = []
/** The scopes of the `tidyAsync` calls that have not resolved yet. */
const asyncScopes = new Set<Set<Tensor>>()
/** Number of tensors created so far, the `serial` of the next one. */
let created = 0

/** Cotangent of one input of an operation. A function is only called if the input is differentiated. */
export type Cotangent = Tensor | null | undefined | (() => Tensor | null | undefined)

/** Node of the autograd graph: maps the cotangent of the output to cotangents of the inputs. */
export interface GradNode {
  /** The inputs with gradient. */
  inputs: Tensor[]
  /** The tensors whose values the vjp reads. `tidy` keeps them with the graph and frees the other tensors of it. */
  reads: Tensor[]
  /**
   * The vector-Jacobian product: for the cotangent `grad` of the output, the cotangent of each entry of `inputs` in the
   * same order. `null` or `undefined` stands for zero.
   */
  vjp: (grad: Tensor) => (Tensor | null | undefined)[]
}

/** Whether `record` attaches vjps at the moment. */
let gradEnabled = true

/**
 * Run `fn` without recording operations for differentiation, as `torch.no_grad`.
 *
 * Tensors created in `fn` have no graph and do not require gradients, also if their inputs do. The previous state is
 * restored when `fn` returns or throws.
 *
 * @param fn - Synchronous function to run.
 * @returns The result of `fn`.
 */
export const noGrad = <T>(fn: () => T): T => withGrad(false, fn)

/**
 * Run `fn` with recording for differentiation switched on or off, as `torch.set_grad_enabled`. The previous state is
 * restored when `fn` returns or throws.
 *
 * @param enabled - Whether operations in `fn` are recorded.
 * @param fn - Synchronous function to run.
 * @returns The result of `fn`.
 */
export function withGrad<T>(enabled: boolean, fn: () => T): T {
  const previous = gradEnabled
  gradEnabled = enabled
  try {
    return fn()
  } finally {
    gradEnabled = previous
  }
}

/** Argument of an element-wise operation: a tensor, or a scalar that broadcasts like a tensor without dimensions. */
export type Operand = Tensor | Scalar

/**
 * Attach the vector-Jacobian product of an operation to its result.
 *
 * `vjp` returns one cotangent per entry of `inputs`. It may only read the values of the tensors in `reads`, by default
 * `out` and all `inputs`, so that `tidy` can tell which tensors a graph needs; shapes and dtypes are always there.
 * Cotangents are reduced to the shape and dtype of their input by the engine.
 *
 * Nothing is recorded inside `noGrad` or if no input requires gradients; otherwise `out` is marked as requiring
 * gradients.
 *
 * @param out - Result of the operation.
 * @param inputs - Arguments of the operation. Scalars and tensors that do not require gradients are skipped.
 * @param vjp - Maps the cotangent of `out` to the cotangents of `inputs`. A cotangent given as a function is only
 *   evaluated if its input requires gradients.
 * @param reads - Tensors whose values `vjp` reads.
 * @returns `out`.
 */
export function record(out: Tensor, inputs: Operand[], vjp: (grad: Tensor) => Cotangent[], reads?: Tensor[]): Tensor {
  if (!gradEnabled) return out
  const tracked = inputs.map((x) => x instanceof Tensor && x.requiresGrad)
  if (!tracked.some(Boolean)) return out
  const evaluate = (cotangent: Cotangent): Tensor | null | undefined => (typeof cotangent === 'function' ? cotangent() : cotangent)
  out.requiresGrad = true
  out.node = {
    inputs: inputs.filter((_, k) => tracked[k]) as Tensor[],
    reads: reads ?? [out, ...(inputs.filter((x) => x instanceof Tensor) as Tensor[])],
    vjp: (grad) =>
      vjp(grad)
        .filter((_, k) => tracked[k])
        .map(evaluate),
  }
  return out
}

/**
 * N-dimensional array in the memory of the backend, with the semantics of a PyTorch tensor.
 *
 * A tensor is a strided view of a `Storage`: element `(i_0, ..., i_k)` is at position
 * `offset + sum_d i_d * strides[d]`. Tensors are immutable; operations return new tensors, or views that share the
 * storage. Kernels are queued when an operation is called and run asynchronously, so values are only available through
 * the asynchronous `data`, `values` and `item`.
 *
 * The memory is not garbage collected in time: tensors are freed with `dispose`, or by the scopes `tidy`, `tidyAsync`
 * and `step`. The operations are available as functions and as methods, `x.add(y)` being `add(x, y)`.
 */
export class Tensor {
  /** Sizes of the dimensions. */
  readonly shape: Shape
  /** Element type. */
  readonly dtype: DType
  /**
   * Distance in the storage, in elements, between neighbours along each dimension. Zero for a broadcast dimension,
   * negative for a flipped one.
   */
  readonly strides: readonly number[]
  /** Position of the first element in the storage, in elements. */
  readonly offset: number
  /** The memory, which views share. */
  readonly storage: Storage
  /** Counts the tensors in the order of their creation. */
  readonly serial = created++
  /** Host copy of the values, kept for integer tensors created from host data so they can be used as indices. */
  host?: Int32Array
  /** The operation that created the tensor, if it was recorded for differentiation. */
  node?: GradNode
  /** Whether operations on the tensor are recorded for differentiation. */
  requiresGrad = false
  /** Whether `dispose` was called. The values of a disposed tensor must not be used. */
  disposed = false
  /** Set by `keep`: only `dispose` frees the tensor. */
  kept = false

  /**
   * Create a view of `storage`. The tensor is registered with the innermost running `tidy` scope.
   *
   * @param storage - Memory holding the elements, which is retained.
   * @param shape - Sizes of the dimensions.
   * @param dtype - Element type.
   * @param strides - Strides in elements, by default those of a dense tensor in C order.
   * @param offset - Position of the first element in elements.
   * @throws If `shape` has more than `MAX_RANK` dimensions.
   */
  constructor(storage: Storage, shape: Shape, dtype: DType, strides?: readonly number[], offset = 0) {
    if (shape.length > MAX_RANK) throw new Error(`Tensors with more than ${MAX_RANK} dimensions are not supported`)
    this.storage = storage.retain()
    this.shape = shape
    this.dtype = dtype
    this.strides = strides ?? contiguousStrides(shape)
    this.offset = offset
    finalizer.register(this, storage, this)
    scopes.at(-1)?.add(this)
  }

  /**
   * New contiguous tensor with uninitialised values, for kernels to write to.
   *
   * @param shape - Shape of the tensor.
   * @param dtype - Element type.
   */
  static empty(shape: Shape, dtype: DType): Tensor {
    return new Tensor(new Storage(acquire(Math.max(1, sizeOf(shape)) * bytesOf(dtype))), shape, dtype)
  }

  /** Number of dimensions. */
  get rank(): number {
    return this.shape.length
  }

  /** Number of elements. */
  get size(): number {
    return sizeOf(this.shape)
  }

  /**
   * Whether the elements are stored densely in C order: every dimension of size other than one has the stride of
   * `contiguousStrides`. The offset may be non-zero.
   */
  get isContiguous(): boolean {
    const natural = contiguousStrides(this.shape)
    return this.shape.every((n, d) => n === 1 || this.strides[d] === natural[d])
  }

  /**
   * Another view of the same storage. Does not record a gradient and does not check that the view stays inside the
   * storage.
   *
   * @param shape - Shape of the view.
   * @param strides - Strides of the view in elements.
   * @param offset - Position of its first element in elements.
   * @param dtype - Element type the memory is read as, by default the one of this tensor.
   */
  view(shape: Shape, strides: readonly number[], offset: number, dtype: DType = this.dtype): Tensor {
    return new Tensor(this.storage, shape, dtype, strides, offset)
  }

  /**
   * A new handle of the same values that is cut off from the autograd graph, as `torch.Tensor.detach`. It shares the
   * storage and can be disposed on its own.
   */
  detach(): Tensor {
    const out = this.view(this.shape, this.strides, this.offset)
    out.host = this.host
    return out
  }

  /**
   * Release this tensor. The memory is given back once no other view uses it and pending reads are done. Disposing
   * twice does nothing.
   */
  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    finalizer.unregister(this)
    for (const scope of scopes) scope.delete(this)
    for (const scope of asyncScopes) scope.delete(this)
    this.storage.free()
  }

  /**
   * Copy the values to the host in C order, after the queued kernels have run.
   *
   * @returns A `Float32Array` for `float32` and `complex64`, where complex values are interleaved as (re, im), and an
   *   `Int32Array` for `int32` and `bool` (zero or one).
   */
  async data(): Promise<Float32Array | Int32Array> {
    // the detached view is freed at once, or it would keep the memory of this tensor until garbage collection
    const dense = this.isContiguous ? this : tidy(() => map.copy(this.detach()))
    // the values stay in place until they are read, also if the tensor is disposed meanwhile
    const storage = dense.storage.retain()
    if (dense !== this) dense.dispose()
    const bytes = await download(storage.buffer, dense.offset * bytesOf(this.dtype), this.size * bytesOf(this.dtype)).finally(() => storage.free())
    if (this.dtype === 'float32' || this.dtype === 'complex64') return new Float32Array(bytes)
    return new Int32Array(bytes)
  }

  /** The values in C order as numbers, booleans (`bool`) or `Complex` (`complex64`). */
  async values(): Promise<Scalar[]> {
    const data = await this.data()
    if (this.dtype === 'bool') return Array.from(data, (v) => v !== 0)
    if (!isComplex(this.dtype)) return Array.from(data)
    return Array.from({ length: this.size }, (_, i) => new Complex(data[2 * i], data[2 * i + 1]))
  }

  /**
   * The value of a tensor with a single element, as a number. A boolean is zero or one; of a complex value only the
   * real part is returned.
   *
   * @throws If the tensor does not have exactly one element.
   */
  async item(): Promise<number> {
    if (this.size !== 1) throw new Error(`item() needs a single element, got shape [${this.shape}]`)
    return (await this.data())[0]
  }

  toString(): string {
    return `Tensor(shape=[${this.shape}], dtype=${this.dtype})`
  }

  // Operations as methods: `x.add(y)` is `add(x, y)`. See the functions for documentation.

  /** `this + other`, see `add`. */
  add(other: Operand): Tensor {
    return map.add(this, other)
  }
  /** `this - other`, see `sub`. */
  sub(other: Operand): Tensor {
    return map.sub(this, other)
  }
  /** `other - this`, see `sub`. */
  rsub(other: Operand): Tensor {
    return map.sub(other, this)
  }
  /** `this * other`, see `mul`. */
  mul(other: Operand): Tensor {
    return map.mul(this, other)
  }
  /** `this / other`, see `div`. */
  div(other: Operand): Tensor {
    return map.div(this, other)
  }
  /** `floor(this / other)`, see `floorDivide`. */
  floorDivide(other: Operand): Tensor {
    return map.floorDivide(this, other)
  }
  /** Remainder of the division by `other`, with the sign of `other`. See `remainder`. */
  remainder(other: Operand): Tensor {
    return map.remainder(this, other)
  }
  /** `this ^ other`, see `pow`. */
  pow(other: Operand): Tensor {
    return map.pow(this, other)
  }
  /** Element-wise maximum with `other`, see `maximum`. */
  maximum(other: Operand): Tensor {
    return map.maximum(this, other)
  }
  /** Element-wise minimum with `other`, see `minimum`. */
  minimum(other: Operand): Tensor {
    return map.minimum(this, other)
  }
  /** Angle of the points with ordinate `this` and abscissa `other`, see `atan2`. */
  atan2(other: Operand): Tensor {
    return map.atan2(this, other)
  }
  /** `this == other` as `bool`, see `eq`. */
  eq(other: Operand): Tensor {
    return map.eq(this, other)
  }
  /** `this != other` as `bool`, see `ne`. */
  ne(other: Operand): Tensor {
    return map.ne(this, other)
  }
  /** `this < other` as `bool`, see `lt`. */
  lt(other: Operand): Tensor {
    return map.lt(this, other)
  }
  /** `this <= other` as `bool`, see `le`. */
  le(other: Operand): Tensor {
    return map.le(this, other)
  }
  /** `this > other` as `bool`, see `gt`. */
  gt(other: Operand): Tensor {
    return map.gt(this, other)
  }
  /** `this >= other` as `bool`, see `ge`. */
  ge(other: Operand): Tensor {
    return map.ge(this, other)
  }
  /** Logical and with `other`, see `logicalAnd`. */
  logicalAnd(other: Operand): Tensor {
    return map.logicalAnd(this, other)
  }
  /** Logical or with `other`, see `logicalOr`. */
  logicalOr(other: Operand): Tensor {
    return map.logicalOr(this, other)
  }
  /** Logical negation, see `logicalNot`. */
  logicalNot(): Tensor {
    return map.logicalNot(this)
  }
  /** `-this`, see `neg`. */
  neg(): Tensor {
    return map.neg(this)
  }
  /** Absolute value, the magnitude of complex values. See `abs`. */
  abs(): Tensor {
    return map.abs(this)
  }
  /** Sign, for complex values `this / |this|`. See `sgn`. */
  sgn(): Tensor {
    return map.sgn(this)
  }
  /** Complex conjugate, see `conj`. */
  conj(): Tensor {
    return map.conj(this)
  }
  /** Phase in rad, see `angle`. */
  angle(): Tensor {
    return map.angle(this)
  }
  /** Exponential, see `exp`. */
  exp(): Tensor {
    return map.exp(this)
  }
  /** `exp(this) - 1`, see `expm1`. */
  expm1(): Tensor {
    return map.expm1(this)
  }
  /** Natural logarithm, see `log`. */
  log(): Tensor {
    return map.log(this)
  }
  /** `log(1 + this)`, see `log1p`. */
  log1p(): Tensor {
    return map.log1p(this)
  }
  /** Square root, see `sqrt`. */
  sqrt(): Tensor {
    return map.sqrt(this)
  }
  /** `this * this`, see `square`. */
  square(): Tensor {
    return map.square(this)
  }
  /** `1 / this`, see `reciprocal`. */
  reciprocal(): Tensor {
    return map.reciprocal(this)
  }
  /** Sine, see `sin`. */
  sin(): Tensor {
    return map.sin(this)
  }
  /** Cosine, see `cos`. */
  cos(): Tensor {
    return map.cos(this)
  }
  /** Tangent, see `tan`. */
  tan(): Tensor {
    return map.tan(this)
  }
  /** Inverse sine, see `asin`. */
  asin(): Tensor {
    return map.asin(this)
  }
  /** Inverse cosine, see `acos`. */
  acos(): Tensor {
    return map.acos(this)
  }
  /** Inverse tangent, see `atan`. */
  atan(): Tensor {
    return map.atan(this)
  }
  /** Hyperbolic sine, see `sinh`. */
  sinh(): Tensor {
    return map.sinh(this)
  }
  /** Hyperbolic cosine, see `cosh`. */
  cosh(): Tensor {
    return map.cosh(this)
  }
  /** Hyperbolic tangent, see `tanh`. */
  tanh(): Tensor {
    return map.tanh(this)
  }
  /** Logistic function `1 / (1 + exp(-this))`, see `sigmoid`. */
  sigmoid(): Tensor {
    return map.sigmoid(this)
  }
  /** `max(this, 0)`, see `relu`. */
  relu(): Tensor {
    return map.relu(this)
  }
  /** Error function, see `erf`. */
  erf(): Tensor {
    return map.erf(this)
  }
  /** Normalised sinc `sin(pi this) / (pi this)`, see `sinc`. */
  sinc(): Tensor {
    return map.sinc(this)
  }
  /** Largest integer not above each value, see `floor`. */
  floor(): Tensor {
    return map.floor(this)
  }
  /** Smallest integer not below each value, see `ceil`. */
  ceil(): Tensor {
    return map.ceil(this)
  }
  /** Nearest integer, halves to the even one. See `round`. */
  round(): Tensor {
    return map.round(this)
  }
  /** Whether each value is neither infinite nor NaN, see `isFinite`. */
  isFinite(): Tensor {
    return map.isFinite(this)
  }
  /** Whether each value is NaN, see `isNaN`. */
  isNaN(): Tensor {
    return map.isNaN(this)
  }
  /** Copy into a new contiguous tensor, see `copy`. */
  copy(): Tensor {
    return map.copy(this)
  }
  /** This tensor if it is contiguous, a contiguous copy otherwise. See `contiguous`. */
  contiguous(): Tensor {
    return map.contiguous(this)
  }
  /** Real part, see `realPart`. */
  real(): Tensor {
    return map.realPart(this)
  }
  /** Imaginary part, see `imagPart`. */
  imag(): Tensor {
    return map.imagPart(this)
  }
  /** Limit the values to `[min, max]`, see `clamp`. */
  clamp(min?: number, max?: number): Tensor {
    return map.clamp(this, min, max)
  }
  /** Convert to `dtype`, see `cast`. */
  cast(dtype: DType): Tensor {
    return map.cast(this, dtype)
  }
  /** Sum over `dims`, see `sum`. */
  sum(dims?: number | number[], keepdim = false): Tensor {
    return reduce.sum(this, dims, keepdim)
  }
  /** Mean over `dims`, see `mean`. */
  mean(dims?: number | number[], keepdim = false): Tensor {
    return reduce.mean(this, dims, keepdim)
  }
  /** Product over `dims`, see `prod`. */
  prod(dims?: number | number[], keepdim = false): Tensor {
    return reduce.prod(this, dims, keepdim)
  }
  /** Largest value over `dims`, see `max`. Unlike `torch.Tensor.max` it returns the values only. */
  max(dims?: number | number[], keepdim = false): Tensor {
    return reduce.max(this, dims, keepdim)
  }
  /** Smallest value over `dims`, see `min`. Unlike `torch.Tensor.min` it returns the values only. */
  min(dims?: number | number[], keepdim = false): Tensor {
    return reduce.min(this, dims, keepdim)
  }
  /** Whether any element over `dims` is non-zero, see `any`. */
  any(dims?: number | number[], keepdim = false): Tensor {
    return reduce.any(this, dims, keepdim)
  }
  /** Whether all elements over `dims` are non-zero, see `all`. */
  all(dims?: number | number[], keepdim = false): Tensor {
    return reduce.all(this, dims, keepdim)
  }
  /** Euclidean norm over `dims`, see `norm`. */
  norm(dims?: number | number[], keepdim = false): Tensor {
    return reduce.norm(this, dims, keepdim)
  }
  /** Variance over `dims`, see `variance`. */
  var(dims?: number | number[], keepdim = false, correction = 1): Tensor {
    return reduce.variance(this, dims, keepdim, correction)
  }
  /** Standard deviation over `dims`, see `std`. */
  std(dims?: number | number[], keepdim = false, correction = 1): Tensor {
    return reduce.std(this, dims, keepdim, correction)
  }
  /** Index of the largest value along `dim`, see `argmax`. */
  argmax(dim: number, keepdim = false): Tensor {
    return reduce.argmax(this, dim, keepdim)
  }
  /** Index of the smallest value along `dim`, see `argmin`. */
  argmin(dim: number, keepdim = false): Tensor {
    return reduce.argmin(this, dim, keepdim)
  }
  /** Matrix product `this @ other` over the last two dimensions, see `matmul`. */
  matmul(other: Tensor): Tensor {
    return reduce.matmul(this, other)
  }
  /** Sum of `conj(this) * other` over `dims`, see `vdot`. */
  vdot(other: Tensor, dims?: number | number[], keepdim = false): Tensor {
    return reduce.vdot(this, other, dims, keepdim)
  }
  /** Same elements in a new shape, see `reshape`. */
  reshape(shape: Shape): Tensor {
    return views.reshape(this, shape)
  }
  /** Rearrange the dimensions with an einops pattern, see `rearrange`. */
  rearrange(pattern: string, sizes?: Readonly<Record<string, number>>): Tensor {
    return rearrange(this, pattern, sizes)
  }
  /** Join the dimensions `start` to `end` into one, see `flatten`. */
  flatten(start = 0, end = -1): Tensor {
    return views.flatten(this, start, end)
  }
  /** Split dimension `dim` into `sizes`, see `unflatten`. */
  unflatten(dim: number, sizes: Shape): Tensor {
    return views.unflatten(this, dim, sizes)
  }
  /** Reorder the dimensions, see `permute`. */
  permute(dims: readonly number[]): Tensor {
    return views.permute(this, dims)
  }
  /** Move dimensions to new positions, see `moveaxis`. */
  moveaxis(source: number | number[], destination: number | number[]): Tensor {
    return views.moveaxis(this, source, destination)
  }
  /** Swap two dimensions, by default the last two. See `transpose`. */
  transpose(dim0 = -2, dim1 = -1): Tensor {
    return views.transpose(this, dim0, dim1)
  }
  /** Conjugate transpose of the last two dimensions, see `adjoint`. */
  adjoint(): Tensor {
    return views.adjoint(this)
  }
  /** Broadcast to `shape` without copying, see `expand`. */
  expand(shape: Shape): Tensor {
    return views.expand(this, shape)
  }
  /** Insert `n` dimensions of size one at `dim`, see `unsqueeze`. */
  unsqueeze(dim: number, n = 1): Tensor {
    return views.unsqueeze(this, dim, n)
  }
  /** Remove dimensions of size one, see `squeeze`. */
  squeeze(dim?: number | number[]): Tensor {
    return views.squeeze(this, dim)
  }
  /** Reverse the order of the elements along `dims`, see `flip`. */
  flip(dims: number | number[]): Tensor {
    return views.flip(this, dims)
  }
  /** Elements, slices, positions or masks along the dimensions, see `index`. */
  index(...specs: views.Index[]): Tensor {
    return views.index(this, ...specs)
  }
  /** The range `[start, start + length)` along `dim`, see `narrow`. */
  narrow(dim: number, start: number, length: number): Tensor {
    return views.narrow(this, dim, start, length)
  }
  /** Element `i` along `dim`, without that dimension. See `select`. */
  select(dim: number, i: number): Tensor {
    return views.select(this, dim, i)
  }
  /** Pad the last dimensions with zeros or crop them, see `pad`. */
  pad(widths: readonly (readonly [number, number])[]): Tensor {
    return views.pad(this, widths)
  }
  /** Shift the elements cyclically along `dims`, see `roll`. */
  roll(shifts: number | number[], dims: number | number[]): Tensor {
    return views.roll(this, shifts, dims)
  }
  /** Move the zero frequency to the centre of `dims`, see `fftshift`. */
  fftshift(dims: number[]): Tensor {
    return views.fftshift(this, dims)
  }
  /** Inverse of `fftshift`, see `ifftshift`. */
  ifftshift(dims: number[]): Tensor {
    return views.ifftshift(this, dims)
  }
  /** Cumulative sum along `dim`, see `cumsum`. */
  cumsum(dim: number): Tensor {
    return reduce.cumsum(this, dim)
  }
  /** View of a complex tensor as real with a last dimension (re, im), see `viewAsReal`. */
  viewAsReal(): Tensor {
    return views.viewAsReal(this)
  }
  /** View of a real tensor with a last dimension (re, im) as complex, see `viewAsComplex`. */
  viewAsComplex(): Tensor {
    return views.viewAsComplex(this)
  }
  /** The slices along `dim` as a list, see `unbind`. */
  unbind(dim = 0): Tensor[] {
    return views.unbind(this, dim)
  }
  /** Discrete Fourier transform along `dims`, see `fft`. */
  fft(dims: number | number[] = -1, norm: fourier.FFTNorm = 'backward', centered = false): Tensor {
    return fourier.fft(this, dims, norm, centered)
  }
  /** Inverse discrete Fourier transform along `dims`, see `ifft`. */
  ifft(dims: number | number[] = -1, norm: fourier.FFTNorm = 'backward', centered = false): Tensor {
    return fourier.ifft(this, dims, norm, centered)
  }
  /** The slices at `indices` along `dim`, see `indexSelect`. */
  indexSelect(dim: number, indices: gather.Indices): Tensor {
    return gather.indexSelect(this, dim, indices)
  }
  /** The values at the positions `indices` along `dim`, see `takeAlongDim`. */
  takeAlongDim(indices: Tensor, dim: number): Tensor {
    return gather.takeAlongDim(this, indices, dim)
  }
  /** Sum the slices along `dim` into a tensor of `size` along `dim` at `indices`, see `indexAdd`. */
  indexAdd(dim: number, indices: gather.Indices, size: number): Tensor {
    return gather.indexAdd(this, dim, indices, size)
  }
}

/**
 * Add the tensors that `value` holds to `held`, together with the tensors that the vjps of their graphs read.
 *
 * Graphs are not followed beyond tensors created before the tensor number `since`.
 */
function collect(value: unknown, held: Set<Tensor>, since = 0): Set<Tensor> {
  const seen = new Set<unknown>()
  const pending: [item: unknown, read: boolean][] = [[value, true]]
  while (pending.length) {
    const [item, read] = pending.pop()!
    if (item instanceof Tensor) {
      if (read) held.add(item)
      if (seen.has(item) || item.serial < since || !item.node) continue
      seen.add(item)
      for (const input of item.node.inputs) pending.push([input, false])
      for (const input of item.node.reads) pending.push([input, true])
    } else if (item !== null && typeof item === 'object' && !seen.has(item) && !ArrayBuffer.isView(item) && !(item instanceof Storage)) {
      seen.add(item)
      const children = item instanceof Map || item instanceof Set ? [...item.values()] : Object.values(item)
      for (const child of children) pending.push([child, true])
    }
  }
  return held
}

/** Dispose the tensors of `scope` that `result` does not hold and hand the others to the enclosing scope. */
function close(scope: Set<Tensor>, result: unknown, since = 0): void {
  const held = collect(result, new Set(), since)
  const parent = scopes.at(-1)
  // last created first: the pool then hands the buffers out in the same order again
  for (const tensor of [...scope].reverse()) {
    if (!held.has(tensor)) tensor.dispose()
    else parent?.add(tensor)
  }
}

/**
 * Run `fn` and dispose every tensor created in it that is not reachable from its result, as `tf.tidy`.
 *
 * The result may be a tensor, or arrays and objects holding tensors, e.g. an operator. Tensors whose values the
 * autograd graph of a result needs are kept as well, and so are tensors marked with `keep`. The kept tensors pass to
 * the enclosing `tidy`, if there is one. `fn` has to be synchronous; asynchronous code uses `tidyAsync`.
 *
 * @param fn - Synchronous function to run.
 * @returns The result of `fn`.
 * @throws If `fn` returns a promise.
 */
export function tidy<T>(fn: () => T): T {
  const scope = new Set<Tensor>()
  const since = created
  scopes.push(scope)
  let result: T | undefined
  try {
    result = fn()
    if (result instanceof Promise) throw new Error('tidy needs a synchronous function. Use tidyAsync for asynchronous code.')
    return result
  } finally {
    scopes.pop()
    close(scope, result instanceof Promise ? undefined : result, since)
  }
}

/**
 * Takes ownership for a `tidyAsync`. Called with a synchronous function, it runs the function, owns the tensors created
 * in it and returns its result. Called with any other value, it owns the tensors the value holds, except kept ones, and
 * returns the value.
 */
export type Own = <T>(value: T | (() => T)) => T

/**
 * `tidy` for asynchronous code: dispose every tensor that `fn` owns once it resolves or rejects, except those its
 * result holds.
 *
 * Other tensor code may run while `fn` awaits and must not be touched, so `fn` states what it owns: `own(() => ...)`
 * runs a synchronous function and owns the tensors created in it, and `own(await f())` owns the tensors of a value that
 * an awaited function returned.
 *
 * @param fn - Asynchronous function that gets `own`.
 * @returns The result of `fn`.
 */
export async function tidyAsync<T>(fn: (own: Own) => Promise<T>): Promise<T> {
  const scope = new Set<Tensor>()
  const own: Own = (value) => {
    if (typeof value !== 'function') {
      for (const tensor of collect(value, new Set())) if (!tensor.kept) scope.add(tensor)
      return value
    }
    scopes.push(scope)
    try {
      return (value as () => never)()
    } finally {
      scopes.pop()
    }
  }
  asyncScopes.add(scope)
  let result: T | undefined
  try {
    result = await fn(own)
    return result
  } finally {
    asyncScopes.delete(scope)
    close(scope, result)
  }
}

/**
 * The value of the single element that the synchronous `fn` computes. The tensors created in `fn` are disposed.
 *
 * @param fn - Function returning a tensor with one element.
 * @returns Its value as a number, see `Tensor.item`.
 */
export const item = (fn: () => Tensor): Promise<number> => tidyAsync((own) => own(fn).item())

/**
 * Run `fn` and return its result together with the tensors created in it, which stay with the enclosing scopes.
 *
 * @param fn - Synchronous function to run.
 * @returns The result and the set of tensors created, including views and intermediate results.
 */
export function createdIn<T>(fn: () => T): [result: T, tensors: Set<Tensor>] {
  const scope = new Set<Tensor>()
  scopes.push(scope)
  try {
    return [fn(), scope]
  } finally {
    scopes.pop()
    const parent = scopes.at(-1)
    if (parent) for (const tensor of scope) parent.add(tensor)
  }
}

/**
 * Advance the state of an iteration: run `fn` like `tidy` and also dispose the tensors of `state` that the new state no
 * longer holds. An iteration ends with `step(state, (state) => result)`, which leaves only the result.
 *
 * The initial state has to own its tensors. Use `x.detach()` to get a handle of a tensor that came from outside. Kept
 * tensors are not disposed.
 *
 * @param state - Current state: a tensor, or arrays and objects holding tensors.
 * @param fn - Computes the next state from the current one.
 * @returns The next state.
 */
export function step<S, T = S>(state: S, fn: (state: S) => T): T {
  const next = tidy(() => fn(state))
  // only what the state holds itself: the tensors that its graph reads belong to others
  const [before, after] = [collect(state, new Set(), Infinity), collect(next, new Set())]
  for (const t of before) if (!after.has(t) && !t.kept) t.dispose()
  return next
}

/**
 * Exclude the tensors reachable from `value` from disposal by `tidy`, `tidyAsync` and `step`, e.g. for caches or to use
 * the status of an optimizer after its callback returned.
 *
 * Kept tensors, and the tensors their graphs read, live until `dispose` is called on them.
 *
 * @param value - A tensor, or arrays and objects holding tensors.
 * @returns `value`.
 */
export function keep<T>(value: T): T {
  for (const t of collect(value, new Set())) {
    t.kept = true
    for (const scope of [...scopes, ...asyncScopes]) scope.delete(t)
  }
  return value
}

/**
 * Run `fn` like `tidy` and `keep` the tensors created for its result: for what an object creates after its construction
 * and holds on to, which the scope of the code that asked for it first must not free.
 *
 * @param fn - Synchronous function to run.
 * @returns The result of `fn`.
 */
export function keepCreated<T>(fn: () => T): T {
  const [result, tensors] = createdIn(() => tidy(fn))
  keep(tensors)
  return result
}

/** A value or arrays of values nested to any depth. All arrays of a level have to have the same length. */
export type NestedArray<T> = T | NestedArray<T>[]
/** Data that `tensor` turns into a tensor: a tensor, a scalar, nested arrays of scalars or a typed array. */
export type TensorLike = Tensor | NestedArray<Scalar> | Float32Array | Int32Array | Uint32Array

/** Shape of nested arrays, from the first element of each level. */
function inferShape(data: NestedArray<Scalar>): number[] {
  const shape: number[] = []
  for (let level = data; Array.isArray(level); level = level[0]) shape.push(level.length)
  return shape
}

/**
 * Create a tensor from host data, as `torch.tensor`.
 *
 * Nested arrays give the shape. Their dtype is `complex64` if any value is a `Complex`, `bool` if all values are
 * booleans, and `float32` otherwise: unlike in PyTorch, integers become `float32` unless `dtype: 'int32'` is given. A
 * typed array is one-dimensional unless `shape` is given, and is `float32` for a `Float32Array` and `int32` otherwise;
 * a `Float32Array` with `dtype: 'complex64'` holds interleaved (re, im) pairs. A tensor is cast and reshaped, and
 * returned as it is without options.
 *
 * Tensors of dtype `int32` keep a copy of their values on the host, so that they can be used as indices.
 *
 * @param data - Values in C order.
 * @param options.shape - Shape of the result. The number of values has to match.
 * @param options.dtype - Element type the values are converted to.
 * @returns The tensor, which does not require gradients.
 * @throws If the number of values does not match `shape`.
 */
export function tensor(data: TensorLike, options: { shape?: Shape; dtype?: DType } = {}): Tensor {
  let dtype = options.dtype
  let shape = options.shape
  if (data instanceof Tensor) {
    let out = data
    if (dtype) out = map.cast(out, dtype)
    if (shape) out = views.reshape(out, shape)
    return out
  }
  let values: Float32Array | Int32Array
  if (ArrayBuffer.isView(data)) {
    dtype ??= data instanceof Float32Array ? 'float32' : 'int32'
    const wanted = dtype === 'float32' || dtype === 'complex64' ? Float32Array : Int32Array
    values = data instanceof wanted ? data : wanted.from(data)
    shape ??= [values.length / (dtype === 'complex64' ? 2 : 1)]
  } else {
    shape ??= inferShape(data)
    const flat = ([data] as unknown[]).flat(Infinity) as Scalar[]
    dtype ??= flat.some((v) => v instanceof Complex)
      ? 'complex64'
      : flat.length && flat.every((v) => typeof v === 'boolean')
        ? 'bool'
        : 'float32'
    if (dtype === 'complex64') {
      values = new Float32Array(2 * flat.length)
      flat.forEach((v, i) => {
        if (v instanceof Complex) values.set([v.re, v.im], 2 * i)
        else values[2 * i] = Number(v)
      })
    } else if (dtype === 'float32') values = Float32Array.from(flat, Number)
    else values = Int32Array.from(flat, Number)
  }
  if (values.length !== sizeOf(shape) * (dtype === 'complex64' ? 2 : 1)) {
    throw new Error(`Got ${values.length} values for shape [${shape}] of ${dtype}`)
  }
  const out = new Tensor(new Storage(upload(values.length ? values : new Float32Array(4))), shape, dtype)
  if (dtype === 'int32') out.host = Int32Array.from(values)
  return out
}
