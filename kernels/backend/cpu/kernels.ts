/**
 * The kernels of the CPU backend by the first part of the key that the WebGPU kernels have.
 *
 * A kernel here gets what `run` gets: the key, the meta buffer in the layout of the WGSL kernel and the buffers.
 * It writes the arguments of one or more jobs, with pointers and steps in bytes and dimensions merged where all
 * operands are contiguous, so that the loops of the WebAssembly side run over long rows.
 */
import { bytesOf } from '../../tensor/dtype.ts'
import type { DType } from '../../tensor/dtype.ts'
import { asFloats, asInts } from './memory.ts'
import * as memory from './memory.ts'
import type { Block } from './memory.ts'
import { JOB_HEADER, library, open, submit } from './queue.ts'

/** The dtypes by their number in the arguments of a job. */
const DTYPES: DType[] = ['bool', 'int32', 'float32', 'complex64']
/** Layout of the meta buffer of `stridedMeta` in `tensor/map.ts`. */
const MAX_RANK = 12
const META_INPUTS = 4 + MAX_RANK
const META_SLOT = MAX_RANK + 1
/** Layout of the arguments of a job, see `kernels/strided.ts`. */
const [OP, NIN, RANK, COUNT, SHAPE, SLOT, SLOT_INTS, CELLS, PARAMS, CONSTANT] = [8, 9, 10, 11, 12, 24, 16, 104, 120, 16]

/** An operand of a kernel: a strided view of a block, or a constant. `type` is the dtype the kernel computes with. */
interface Operand {
  block?: Block
  /** Position of the first element in bytes from the start of the block. */
  offset: number
  /** Steps in bytes along each dimension. */
  steps: number[]
  stored: DType
  type: DType
  constant?: [re: number, im: number]
}

/** Error for a kernel that the CPU backend does not have. */
const fail = (key: string): never => {
  throw new Error(`not implemented on the cpu backend: ${key}`)
}

/** Number of the element-wise kernel `name` for inputs of `types`. */
const mapOf = (name: string, types: DType[], key = `map:${name}:${types}`): number => (library.MAPS[`${name}:${types}`] ?? fail(key))[0]

/** Number of elements of `shape`. */
const product = (shape: number[]): number => shape.reduce((a, b) => a * b, 1)

/** Operand `k` of a meta buffer of `stridedMeta` with `rank` dimensions. */
function operandOf(meta: Int32Array, k: number, rank: number, block: Block, stored: DType, type = stored): Operand {
  const base = META_INPUTS + META_SLOT * k
  const bytes = bytesOf(stored)
  return { block, offset: meta[base] * bytes, steps: Array.from(meta.subarray(base + 1, base + 1 + rank), (s) => s * bytes), stored, type }
}

/** Scalar operand `k` of a meta buffer of `stridedMeta`, as a constant of `type`. */
function constantOf(meta: Int32Array, k: number, rank: number, type: DType): Operand {
  const base = META_INPUTS + META_SLOT * k
  const floats = new Float32Array(meta.buffer, meta.byteOffset + 4 * base, 2)
  // integers are stored a second time, as float32 only holds them up to 2^24
  const re = type === 'int32' ? meta[base + 2] : floats[0]
  return { offset: 0, steps: new Array<number>(rank).fill(0), stored: type, type, constant: [re, floats[1]] }
}

/** Contiguous operand over all of `block`. */
const dense = (block: Block, shape: number[], dtype: DType): Operand => ({
  block,
  offset: 0,
  steps: shape.map((_, d) => product(shape.slice(d + 1)) * bytesOf(dtype)),
  stored: dtype,
  type: dtype,
})

/**
 * Drop the dimensions of size one of `[from, to)` and merge neighbours along which every operand is contiguous.
 * Returns the number of dimensions that are left of them.
 */
function merge(shape: number[], operands: Operand[], from: number, to: number): number {
  let end = to
  for (let d = to - 1; d >= from; d--) {
    const inner = d + 1 < end
    const fits = inner && operands.every((x) => x.steps[d] === x.steps[d + 1] * shape[d + 1])
    if (shape[d] !== 1 && !fits) continue
    if (shape[d] !== 1) shape[d + 1] *= shape[d]
    shape.splice(d, 1)
    for (const x of operands) x.steps.splice(d, 1)
    end--
  }
  return end - from
}

/**
 * Queue `kernel` on `operands`, the last of which is the result, over `shape`. `parameters` are written to the
 * end of the arguments. `count` is the number of elements the job is split over, by default all of `shape`.
 */
function strided(kernel: string, op: number, shape: number[], operands: Operand[], parameters: number[] = [], count = product(shape)): void {
  if (shape.length > MAX_RANK || operands.length > 5) throw new Error(`Too many dimensions or operands for the cpu kernel ${kernel}`)
  const at = open(kernel)
  const ints = asInts()
  ints.set([op, operands.length - 1, shape.length, count, ...shape], at + OP)
  operands.forEach((x, k) => {
    const slot = at + SLOT + SLOT_INTS * k
    const [stored, type] = [DTYPES.indexOf(x.stored), DTYPES.indexOf(x.type)]
    if (x.constant) {
      ints[slot + 1] = (type << 2) | type | CONSTANT
      // the constant in the dtype of the kernel, repeated to 16 bytes
      const cell = at + CELLS + 4 * k
      if (x.type === 'complex64') asFloats().set([...x.constant, ...x.constant], cell)
      else if (x.type === 'float32') asFloats().fill(x.constant[0], cell, cell + 4)
      else ints.fill(x.type === 'bool' ? Number(x.constant[0] !== 0) : x.constant[0], cell, cell + 4)
      return
    }
    ints[slot] = x.block!.pointer + x.offset
    ints[slot + 1] = stored | (type << 2) | ((stored === type ? 0 : mapOf(`cast:${x.type}`, [x.stored])) << 8)
    ints.set(x.steps, slot + 2)
  })
  ints.set(parameters, at + PARAMS)
  submit(at)
}

/**
 * A kernel of the CPU backend, with the arguments of `run`: the key of the WebGPU kernel, its meta buffer, the blocks
 * of its buffers, the number of elements and the work per element.
 */
type Handler = (key: string, meta: Int32Array, blocks: Block[], count: number, work: number) => void

/**
 * Queue the kernel number `op` that was translated from WGSL. It reads `meta` and `blocks` as the WebGPU kernel
 * does and computes `count` elements, each with about `work` inner loop iterations.
 */
export function translated(op: number, meta: Int32Array, blocks: Block[], count: number, work: number): void {
  const parameters = upload(meta)
  const at = open('translated')
  asInts().set([op, count, parameters.pointer, ...blocks.map((block) => block.pointer)], at + JOB_HEADER)
  submit(at)
  memory.release(parameters)
}

/** What the keys `map:name:stored:isTensor:types` of the element-wise kernels say, with one entry of the last three per input. */
const maps = new Map<string, { op: number; out: DType; stored: DType[]; isTensor: boolean[]; types: DType[] }>()

function parseMap(key: string): { op: number; out: DType; stored: DType[]; isTensor: boolean[]; types: DType[] } {
  const fields = key.split(':')
  const [stored, isTensor, types] = fields.slice(-3).map((field) => field.split(',')) as [DType[], string[], DType[]]
  const [op, out] = library.MAPS[`${fields.slice(1, -3).join(':')}:${types}`] ?? fail(key)
  const parsed = { op, out, stored, isTensor: isTensor.map((flag) => flag === 'true'), types }
  maps.set(key, parsed)
  return parsed
}

/** Element-wise kernels. */
const map: Handler = (key, meta, blocks) => {
  const { op, out, stored, isTensor, types } = maps.get(key) ?? parseMap(key)
  const shape = Array.from(meta.subarray(4, 4 + meta[2]))
  let tensors = 0
  const operands = types.map((type, k) => (isTensor[k] ? operandOf(meta, k, shape.length, blocks[tensors++], stored[k], type) : constantOf(meta, k, shape.length, type)))
  operands.push(dense(blocks.at(-1)!, shape, out))
  merge(shape, operands, 0, shape.length)
  strided('strided', op, shape, operands)
}

/** `assign:from:to`: a tensor or a scalar written to a view. The meta buffer holds the source and then the target. */
const assign: Handler = (key, meta, blocks) => {
  const [, from, to] = key.split(':') as [string, DType | 'scalar', DType]
  const shape = Array.from(meta.subarray(4, 4 + meta[2]))
  const source = from === 'scalar' ? constantOf(meta, 0, shape.length, to === 'int32' ? to : 'complex64') : operandOf(meta, 0, shape.length, blocks[0], from)
  const operands = [source, operandOf(meta, 1, shape.length, blocks.at(-1)!, to)]
  merge(shape, operands, 0, shape.length)
  strided('strided', source.stored === to ? mapOf('copy', [to]) : mapOf(`cast:${to}`, [source.stored]), shape, operands)
}

/** Queue a job that zeroes `bytes` of `block`. */
function zero(block: Block, bytes: number): void {
  const at = open('fill')
  asInts().set([block.pointer, bytes], at + PARAMS)
  submit(at)
}

/** `embed:dtype`: zeros with a tensor written to a range `[start, step, count]` of each dimension. */
const embed: Handler = (key, meta, blocks) => {
  const dtype = key.split(':')[1] as DType
  const bytes = bytesOf(dtype)
  const full = Array.from(meta.subarray(4, 4 + meta[2]))
  const ranges = full.map((_, d) => meta.subarray(META_INPUTS + 1 + 4 * d, META_INPUTS + 5 + 4 * d))
  const natural = dense(blocks[1], full, dtype).steps
  const shape = ranges.map((range) => range[2])
  zero(blocks[1], product(full) * bytes)
  if (product(shape) === 0) return
  const source: Operand = { block: blocks[0], offset: meta[META_INPUTS] * bytes, steps: ranges.map((range) => range[3] * bytes), stored: dtype, type: dtype }
  const target: Operand = { ...source, block: blocks[1], offset: ranges.reduce((sum, range, d) => sum + range[0] * natural[d], 0), steps: ranges.map((range, d) => range[1] * natural[d]) }
  merge(shape, [source, target], 0, shape.length)
  strided('strided', mapOf('copy', [dtype]), shape, [source, target])
}

/** `take:dtype`: elements at the indices of the second operand along a dimension with step and size at the end of the meta buffer. */
const take: Handler = (key, meta, blocks) => {
  const dtype = key.split(':')[1] as DType
  const shape = Array.from(meta.subarray(4, 4 + meta[2]))
  const extra = META_INPUTS + 2 * META_SLOT
  const operands = [operandOf(meta, 0, shape.length, blocks[0], dtype), operandOf(meta, 1, shape.length, blocks[1], 'int32'), dense(blocks[2], shape, dtype)]
  merge(shape, operands, 0, shape.length)
  strided('take', 0, shape, operands, [meta[extra] * bytesOf(dtype), meta[extra + 1]])
}

/** `indexAdd:dtype`: sums of slices by target, with the step of the sources, the size of a slice and the number of targets at the end of the meta buffer. */
const indexAdd: Handler = (key, meta, blocks) => {
  const dtype = key.split(':')[1] as DType
  const shape = Array.from(meta.subarray(4, 4 + meta[2]))
  const extra = META_INPUTS + META_SLOT
  const operands = [operandOf(meta, 0, shape.length, blocks[0], dtype), dense(blocks[3], shape, dtype)]
  merge(shape, operands, 0, shape.length)
  strided('indexAdd', 0, shape, operands, [meta[extra] * bytesOf(dtype), meta[extra + 1], meta[extra + 2], blocks[1].pointer, blocks[2].pointer])
}

/** Elements of a row and rows of the block of the second matrix that a thread of `matmul` keeps in its cache. */
const MATMUL_BLOCK = [256, 128]

/** Queue a copy of `x` in the dtype of the kernel, without the dimensions along which it is constant. */
function converted(x: Operand, shape: number[]): Operand {
  const own = shape.map((size, d) => (x.steps[d] === 0 ? 1 : size))
  const copy = dense(memory.acquire(product(own) * bytesOf(x.type)), own, x.type)
  strided('strided', mapOf(`cast:${x.type}`, [x.stored]), own, [{ ...x, type: x.stored }, copy])
  return { ...copy, steps: copy.steps.map((step, d) => (x.steps[d] === 0 ? 0 : step)) }
}

/**
 * Queue the reduction of two `inputs` over the last of `kept + reduced` dimensions as the matrix product
 * `out[..., i, k] = sum_j x[..., i, j] y[..., k, j]`, if it is one: one input does not change along `k` and the other
 * not along `i`. Returns whether it is.
 */
function matmul(dtype: DType, shape: number[], inputs: Operand[], out: Operand, kept: number, reduced: number): boolean {
  const [i, k] = [kept - 2, kept - 1]
  const x = inputs.findIndex((a, at) => a.steps[k] === 0 && inputs[1 - at]?.steps[i] === 0)
  const float = dtype === 'float32' || dtype === 'complex64'
  if (inputs.length !== 2 || reduced !== 1 || kept < 2 || x < 0 || !float) return false
  const operands = [inputs[x], inputs[1 - x]].map((a) => (a.stored === dtype ? a : converted(a, shape)))
  const bytes = bytesOf(dtype)
  const row = Math.min(MATMUL_BLOCK[0] * 4, Math.ceil((shape[k] * bytes) / 16) * 16)
  const rows = Math.min(MATMUL_BLOCK[1], Math.ceil(shape[kept] / 4) * 4)
  const count = product(shape.slice(0, k))
  const work = memory.acquire((rows + 1) * row)
  strided('matmul', 0, shape, [...operands, out], [work.pointer, (rows + 1) * row, row, rows, Number(dtype === 'complex64')], count)
  memory.release(work)
  operands.filter((a) => !inputs.includes(a)).forEach((a) => memory.release(a.block!))
  return true
}

/**
 * `conv:transposed:input:weights`: rows along the last dimension by `kernels/conv.ts`, unless that is the
 * dimension of the channels or the dtypes have no kernel there. The translated kernel does these.
 */
const conv: Handler = (key, meta, blocks, count, work) => {
  const [, transposed, ...dtypes] = key.split(':')
  const last = meta[2] - 1
  const mode = ['float32,float32', 'complex64,float32', 'complex64,complex64'].indexOf(`${dtypes}`)
  if (mode < 0 || meta[4] === last) return translated(library.TRANSLATED[key], meta, blocks, count, work)
  const parameters = upload(meta)
  const at = open('conv')
  const rows = count / meta[12 + last]
  asInts().set([mode | (transposed === 'true' ? 4 : 0), rows, parameters.pointer, ...blocks.map((block) => block.pointer)], at + JOB_HEADER)
  submit(at)
  memory.release(parameters)
}

/**
 * `linalg:name:dtype`: the translated kernels, but for `eigh`, which `kernels/eigh.ts` computes in the first of
 * the calls that the Jacobi iteration of the WebGPU kernel is split in.
 */
const linalg: Handler = (key, meta, blocks, count, work) => {
  const [, name, dtype] = key.split(':')
  if (name !== 'eigh') return translated(library.TRANSLATED[key], meta, blocks, count, work)
  const n = meta[2]
  if (!meta[6]) return
  const bytes = 16 * n * n + 64 * n
  const scratch = memory.acquire(bytes)
  const at = open('eigh')
  asInts().set([Number(dtype === 'complex64'), count, n, ...blocks.slice(0, 3).map((block) => block.pointer), scratch.pointer, bytes], at + JOB_HEADER)
  submit(at)
  memory.release(scratch)
}

const REDUCTIONS = ['sum', 'prod', 'max', 'min', 'argmax', 'argmin']
const COMBINE: Record<string, string> = { sum: 'add', prod: 'mul', max: 'maximum', min: 'minimum' }

/**
 * `reduce:op:dtype:dtypes`: the product of the inputs reduced over the dimensions after the first `outerRank`.
 *
 * The loop along which the kernel works on whole blocks is the one with the most contiguous or constant inputs:
 * the last kept dimension, with the result accumulated row by row, or a reduced one. Sums of two inputs that are
 * matrix products go to `matmul`.
 */
const reduce: Handler = (key, meta, blocks) => {
  const [, op, dtype, stored] = key.split(':') as [string, string, DType, string]
  const dtypes = stored.split(',') as DType[]
  const shape = Array.from(meta.subarray(4, 4 + meta[2]))
  const extra = META_INPUTS + META_SLOT * dtypes.length
  if (meta[extra + 2] !== 1) fail(`${key} in chunks`)
  const isArg = op.startsWith('arg')
  const inputs = dtypes.map((type, k) => operandOf(meta, k, shape.length, blocks[k], type, dtype))
  const outer = shape.slice(0, meta[extra])
  const out = dense(blocks.at(-1)!, outer, isArg ? 'int32' : dtype)
  out.steps.push(...shape.slice(outer.length).map(() => 0))
  const operands = [...inputs, out]
  const reduced = merge(shape, operands, meta[extra], shape.length)
  const kept = merge(shape, operands, 0, meta[extra])
  if (op === 'sum' && product(shape) > 0 && matmul(dtype, shape, inputs, out, kept, reduced)) return
  // short blocks are slow whatever their layout is
  const inBlocks = (x: Operand, d: number): boolean => shape[d] >= 16 && (x.steps[d] === 0 || x.steps[d] === bytesOf(x.stored))
  const score = (d: number): number => inputs.filter((x) => inBlocks(x, d)).length + Math.min(shape[d], 1024) / 2048
  let along = -1
  for (let d = kept; d < kept + reduced; d++) if (along < 0 || score(d) > score(along)) along = d
  // an empty reduction writes its neutral element, which only the kernel by elements does
  const rows = !isArg && kept > 0 && product(shape) > 0 && (along < 0 || score(kept - 1) >= score(along))
  if (!rows && !isArg && along >= 0) {
    // the dimension that is reduced block by block comes last
    shape.push(...shape.splice(along, 1))
    for (const x of operands) x.steps.push(...x.steps.splice(along, 1))
  }
  if (!rows && along < 0) {
    shape.push(1)
    for (const x of operands) x.steps.push(0)
  }
  const types = [dtype, dtype]
  let combine = 0
  if (rows) combine = dtype === 'bool' ? mapOf(op === 'max' ? 'logicalOr' : 'logicalAnd', types, key) : mapOf(COMBINE[op], types, key)
  const parameters = [kept, 0, REDUCTIONS.indexOf(op), DTYPES.indexOf(dtype), inputs.length > 1 ? mapOf('mul', types, key) : 0, mapOf('copy', [dtype]), combine]
  strided(rows ? 'reduceRows' : 'reduceElements', 0, shape, operands, parameters, product(shape.slice(0, kept)))
}

export function upload(data: Float32Array | Int32Array | Uint32Array): Block {
  const block = memory.acquire(data.byteLength)
  new Uint8Array(asInts().buffer, block.pointer, data.byteLength).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
  return block
}

/**
 * The kernels that are written for the CPU backend, by the first part of the key of the WebGPU kernel. Kernels without
 * an entry run as the translation of their WGSL.
 */
export const handlers: Record<string, Handler> = { map, assign, embed, take, indexAdd, reduce, conv, linalg }
export { zero }
export type { Handler }
