/** Sparse matrices with a matrix-vector product on the GPU. */
import { defineKernels, kernelHead, product, run } from '../backend/device.ts'
import { isComplex, isFloating, promote, wgslType } from './dtype.ts'
import type { DType } from './dtype.ts'
import { bucketOrder } from './gather.ts'
import { META_INPUTS, PRELUDE, stridedMeta, stridedPositions } from './map.ts'
import { MAX_RANK, Tensor, keepCreated, record, tensor, tidy } from './tensor.ts'
import { normalizeDim } from './views.ts'

/** Row or column numbers on the host. */
type Indices = Int32Array | readonly number[]

/** Index of the parameters of the kernel in its meta buffer. */
const EXTRA = META_INPUTS + MAX_RANK + 1

/** The dtypes of matrix and vectors. */
const FLOATING: DType[] = ['float32', 'complex64']
/** Sum over the entries of the row of each output element, for a matrix and vectors of the given dtypes. */
const kernel = defineKernels('sparse', product(FLOATING, FLOATING), (matrix: DType, x: DType) => {
  let term = 'V[q] * X[p]'
  if (isComplex(matrix) && isComplex(x)) term = 'cmul(V[q], X[p])'
  return `${PRELUDE}
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<${wgslType(x)}>;
@group(0) @binding(2) var<storage, read> start: array<i32>;
@group(0) @binding(3) var<storage, read> column: array<i32>;
@group(0) @binding(4) var<storage, read> V: array<${wgslType(matrix)}>;
@group(0) @binding(5) var<storage, read_write> O: array<${wgslType(promote(matrix, x))}>;`)}
  ${stridedPositions(1, META_INPUTS)}
  let row = (i / M[${EXTRA + 1}]) % M[${EXTRA + 2}];
  var acc = ${wgslType(promote(matrix, x))}();
  for (var q = start[row]; q < start[row + 1]; q++) {
    let p = p0 + column[q] * M[${EXTRA}];
    acc += ${term};
  }
  O[i] = acc;
}`
})

/**
 * Sparse matrix of shape `(rows, columns)` in compressed sparse row layout.
 *
 * The matrix is built on the host from its entries and is constant. The product with the adjoint matrix, which
 * is also the derivative of the product, uses a second compressed layout that is built on first use.
 */
export class SparseMatrix {
  /** Number of rows and columns. */
  readonly shape: readonly [rows: number, columns: number]
  /** Element type of the values. */
  readonly dtype: 'float32' | 'complex64'
  /** Where the entries of each row start, shape `(rows + 1)`. */
  readonly rowStart: Tensor
  /** Column of each entry, ordered by row. */
  readonly columns: Tensor
  /** Value of each entry, ordered by row. */
  readonly values: Tensor
  /** Row, column and value of the entries on the host, ordered by row. */
  private readonly entries: [rows: Int32Array, columns: Int32Array, values: Float32Array]
  /** The adjoint matrix, once it was asked for. */
  private adjointMatrix?: SparseMatrix

  /**
   * Create the matrix from the row, column and value of each entry, in any order. Entries at the same position are
   * summed in the product.
   *
   * @param rows - Row of each entry.
   * @param columns - Column of each entry.
   * @param values - Value of each entry. The values of a complex matrix are interleaved (re, im) pairs.
   * @param shape - Number of rows and columns.
   * @param dtype - Element type of the values.
   * @throws If `rows`, `columns` and `values` do not have the same number of entries.
   */
  constructor(rows: Indices, columns: Indices, values: Float32Array | readonly number[], shape: readonly [number, number], dtype: 'float32' | 'complex64' = 'float32') {
    const width = isComplex(dtype) ? 2 : 1
    if (rows.length !== columns.length || values.length !== width * rows.length) throw new Error('rows, columns and values must have the same number of entries')
    const [order, start] = bucketOrder(rows, shape[0])
    const sorted: [Int32Array, Int32Array, Float32Array] = [new Int32Array(rows.length), new Int32Array(rows.length), new Float32Array(values.length)]
    order.forEach((j, q) => {
      sorted[0][q] = rows[j]
      sorted[1][q] = columns[j]
      for (let k = 0; k < width; k++) sorted[2][width * q + k] = values[width * j + k]
    })
    this.shape = shape
    this.dtype = dtype
    this.entries = sorted
    this.rowStart = tensor(start)
    this.columns = tensor(sorted[1].length ? sorted[1] : new Int32Array(1))
    this.values = tensor(sorted[2].length ? sorted[2] : new Float32Array(width), { dtype })
  }

  /** Number of stored entries. */
  get nnz(): number {
    return this.entries[0].length
  }

  /** The adjoint (conjugate transposed) matrix. It is built on first use and kept. */
  get H(): SparseMatrix {
    if (!this.adjointMatrix) {
      const [rows, columns, values] = this.entries
      const conjugated = isComplex(this.dtype) ? values.map((v, k) => (k % 2 ? -v : v)) : values
      this.adjointMatrix = keepCreated(() => new SparseMatrix(columns, rows, conjugated, [this.shape[1], this.shape[0]], this.dtype))
      this.adjointMatrix.adjointMatrix = this
    }
    return this.adjointMatrix
  }

  /**
   * Product of the matrix with the vectors along dimension `dim` of `x`, which changes the size of that dimension from
   * `columns` to `rows`. Differentiable with respect to `x`.
   *
   * @param x - Tensor with vectors of size `columns` along `dim`. Integers are used as `float32`.
   * @param dim - Dimension of the vectors.
   * @returns The products, with the promoted dtype of matrix and `x`.
   * @throws If the size of `x` along `dim` is not the number of columns.
   */
  matvec(x: Tensor, dim = -1): Tensor {
    if (!isFloating(x.dtype)) return tidy(() => this.matvec(x.cast('float32'), dim))
    const d = normalizeDim(dim, x.rank)
    const [rows, columns] = this.shape
    if (x.shape[d] !== columns) throw new Error(`Matrix with ${columns} columns cannot multiply dimension ${d} of shape [${x.shape}]`)
    const shape = x.shape.with(d, rows)
    const out = Tensor.empty(shape, promote(this.dtype, x.dtype))
    const base = x.view(shape, x.strides.with(d, 0), x.offset)
    const meta = stridedMeta(shape, [base], 3)
    meta[3] = 0
    meta.set([x.strides[d], shape.slice(d + 1).reduce((a, b) => a * b, 1), rows], EXTRA)
    run(
      ...kernel(this.dtype, x.dtype),
      meta,
      [
        { buffer: x.storage.buffer },
        { buffer: this.rowStart.storage.buffer },
        { buffer: this.columns.storage.buffer },
        { buffer: this.values.storage.buffer },
        { buffer: out.storage.buffer, write: true },
      ],
      out.size,
      1 + this.nnz / Math.max(1, rows),
    )
    base.dispose()
    return record(out, [x], (g) => [this.H.matvec(g, d)], [])
  }

  /** Free the GPU memory of the matrix and of its adjoint. */
  dispose(): void {
    for (const matrix of [this, this.adjointMatrix]) {
      matrix?.rowStart.dispose()
      matrix?.columns.dispose()
      matrix?.values.dispose()
    }
  }
}
