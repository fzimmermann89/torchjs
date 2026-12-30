/** The linear memory that holds the tensors of the CPU backend, and its allocator. */

/** A piece of the memory. Tensors and their views share one through `Storage`. */
export class Block {
  /** Address of the first byte in the memory. */
  readonly pointer: number
  /** Number of bytes, a multiple of 64. */
  readonly size: number
  /** The memory that the block is a piece of. */
  readonly session = sessions
  /**
   * @param pointer - Address of the first byte.
   * @param size - Number of bytes.
   */
  constructor(pointer: number, size: number) {
    this.pointer = pointer
    this.size = size
  }
}

/** Bytes of a page of WebAssembly memory. */
const PAGE = 1 << 16
/** Number of memories created so far. Tensors of an earlier one may still be released. */
let sessions = 0
/** Blocks start and end at multiples of this many bytes. */
const ALIGNMENT = 64
/** The memory of the running backend. */
let memory: WebAssembly.Memory | undefined
/** End of the memory handed out so far. */
let top = 0
/** Released blocks by size, and all of them with the longest unused first. */
const bins = new Map<number, Block[]>()
/** All released blocks, the longest unused first. */
const idle = new Set<Block>()
/** Bytes of the blocks in the bins. */
let pooledBytes = 0
/** Default of the bytes that the bins may hold. */
const POOL_LIMIT = 1 << 30
/** Bytes that the bins may hold. */
let poolLimit = POOL_LIMIT
/** Free memory that left the bins, as `[pointer, size]` sorted by pointer with neighbours merged. */
const gaps: [number, number][] = []
/** The view of `asInts`. */
let ints: Int32Array = new Int32Array(0)
/** The view of `asFloats`. */
let floats: Float32Array = new Float32Array(0)
/** Statistics: bytes of all blocks of tensors and of the pool, their peak, and the number of kernels run. */
export const counters = { allocatedBytes: 0, peakBytes: 0, kernels: 0 }

/**
 * Create the memory with its first `reserved` bytes left to the caller. A shared memory reserves address space up
 * to its maximum, so smaller maxima are tried if the 4 GB of 32 bit WebAssembly are refused.
 */
export function create(reserved: number, limit = POOL_LIMIT): WebAssembly.Memory {
  poolLimit = limit
  sessions++
  top = Math.ceil(reserved / ALIGNMENT) * ALIGNMENT
  const initial = Math.ceil(top / PAGE) + 16
  for (let maximum = 65536; ; maximum >>= 1) {
    try {
      memory = new WebAssembly.Memory({ initial, maximum })
      return memory
    } catch (error) {
      if (maximum <= 4096) throw error
    }
  }
}

/** Forget the memory and all blocks. Blocks of the memory that are released later are ignored. */
export function destroy(): void {
  memory = undefined
  bins.clear()
  idle.clear()
  gaps.length = top = pooledBytes = counters.allocatedBytes = 0
}

/** Bytes of the released blocks that are kept for reuse. */
export const pooled = (): number => pooledBytes

/** The memory as 32 bit integers. The view is renewed when the memory has grown. */
export function asInts(): Int32Array {
  if (ints.buffer !== memory!.buffer) ints = new Int32Array(memory!.buffer)
  return ints
}

/** The memory as 32 bit floats. The view is renewed when the memory has grown. */
export function asFloats(): Float32Array {
  if (floats.buffer !== memory!.buffer) floats = new Float32Array(memory!.buffer)
  return floats
}

/** Add `[pointer, pointer + size)` to the gaps. */
function free(pointer: number, size: number): void {
  let k = gaps.findIndex(([start]) => start > pointer)
  if (k < 0) k = gaps.length
  gaps.splice(k, 0, [pointer, size])
  if (k + 1 < gaps.length && pointer + size === gaps[k + 1][0]) gaps.splice(k, 2, [pointer, size + gaps[k + 1][1]])
  if (k > 0 && gaps[k - 1][0] + gaps[k - 1][1] === gaps[k][0]) gaps.splice(k - 1, 2, [gaps[k - 1][0], gaps[k - 1][1] + gaps[k][1]])
}

export function acquire(bytes: number): Block {
  const size = Math.max(ALIGNMENT, Math.ceil(bytes / ALIGNMENT) * ALIGNMENT)
  const free = bins.get(size)
  const block = free?.pop()
  if (block) {
    idle.delete(block)
    pooledBytes -= size
    return block
  }
  counters.allocatedBytes += size
  counters.peakBytes = Math.max(counters.peakBytes, counters.allocatedBytes)
  const gap = gaps.find(([, length]) => length >= size)
  if (gap) {
    const pointer = gap[0]
    gap[0] += size
    gap[1] -= size
    if (!gap[1]) gaps.splice(gaps.indexOf(gap), 1)
    return new Block(pointer, size)
  }
  // a gap at the end of the used memory is too small: the block starts in it
  const last = gaps.at(-1)
  if (last && last[0] + last[1] === top) top = gaps.pop()![0]
  const missing = top + size - memory!.buffer.byteLength
  if (missing > 0) {
    try {
      memory!.grow(Math.ceil(Math.max(missing, Math.min(memory!.buffer.byteLength >> 2, 1 << 28)) / PAGE))
    } catch {
      try {
        memory!.grow(Math.ceil(missing / PAGE))
      } catch {
        throw new Error(`Out of memory on the cpu backend: ${counters.allocatedBytes} bytes are in use, a WebAssembly memory holds at most 4 GB`)
      }
    }
  }
  top += size
  return new Block(top - size, size)
}

/** Return a block to the bins. Above the limit of the pool, the blocks that were not used for the longest time become gaps. */
export function release(block: Block): void {
  if (!memory || block.session !== sessions) return
  if (!bins.get(block.size)?.push(block)) bins.set(block.size, [block])
  idle.add(block)
  pooledBytes += block.size
  for (const oldest of idle) {
    if (pooledBytes <= poolLimit) break
    bins.get(oldest.size)!.shift()
    idle.delete(oldest)
    pooledBytes -= oldest.size
    counters.allocatedBytes -= oldest.size
    free(oldest.pointer, oldest.size)
  }
}
