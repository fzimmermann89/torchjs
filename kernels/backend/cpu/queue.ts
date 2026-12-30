/** Single-threaded Wasm kernels reuse one argument record and one scratch buffer. */
import { asInts } from './memory.ts'

// Kernel generation imports the operation definitions before wasm.ts exists.
export let library: typeof import('./wasm.ts')

export const JOB_HEADER = 8
const JOB_INTS = 128
const SCRATCH_BYTES = 1 << 16
type Kernel = (job: number, part: number, parts: number) => void
let kernels: Record<string, Kernel> = {}
let at = 0
let current: Kernel | undefined

export const reserved = (base: number): number => base + 4 * JOB_INTS + SCRATCH_BYTES

export async function start(memory: WebAssembly.Memory, base: number): Promise<void> {
  library = await import('./wasm.ts')
  const bytes = Uint8Array.from(atob(library.WASM), c => c.charCodeAt(0))
  const abort = () => { throw new Error('Wasm kernel aborted') }
  const { instance } = await WebAssembly.instantiate(bytes, { env: { memory, abort } })
  kernels = instance.exports as Record<string, Kernel>
  at = base >>> 2
  kernels.setScratch(base + 4 * JOB_INTS, 0, 0)
}

export function stop(): void {
  current = undefined
  kernels = {}
}

export function open(name: string): number {
  current = kernels[name]
  if (!current) throw new Error(`The kernels were built without '${name}'`)
  asInts().fill(0, at, at + JOB_INTS)
  return at
}

export function submit(offset: number): void {
  current!(offset << 2, 0, 1)
}
