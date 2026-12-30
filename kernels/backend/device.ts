/** WebGPU device, buffer pool and kernel dispatch, and the switch to the CPU backend of `cpu/`. */
import * as cpu from './cpu/index.ts'
import type { Block, CpuOptions } from './cpu/index.ts'

export type { Block }

/** Threads of a workgroup of the kernels that `kernelHead` declares. */
const WORKGROUP = 256
/**
 * Largest number of workgroups in the first dimension of a dispatch. Kernels with more elements continue in the second.
 */
const MAX_ROW_GROUPS = 32768
/** Usage of the buffers of tensors. */
const USAGE = 0x80 | 0x04 | 0x08 // STORAGE | COPY_SRC | COPY_DST

/** Whether this is Node and not a browser. The windows and workers of Electron are browsers, also with the modules of Node. */
export const isNode = typeof process !== 'undefined' && process.versions?.node !== undefined && !['renderer', 'worker'].includes((process as { type?: string }).type ?? '')

/** The WebGPU device, once `init` has created or received it. */
let device: GPUDevice | undefined
/** Held so that the WebGPU instance outlives `init`: Dawn frees it with this object. */
let instance: GPU | undefined
/** Released buffers by size, and all of them with the longest unused first. */
const pool = new Map<number, GPUBuffer[]>()
const idle = new Set<GPUBuffer>()
/** The buffers of the current device. Tensors of a destroyed device may still be released. */
let current = new WeakSet<GPUBuffer>()
/** Bytes of the buffers in the pool. */
let pooledBytes = 0
/**
 * Bytes that the pool may hold, see `CpuOptions.poolLimit`. It grows by each buffer that is created again after it left
 * the pool: the device frees the old one with a delay, so the iterations of a large problem would run out of memory.
 */
let poolLimit = 1 << 30
/** Number of buffers of each size that left the pool and were not created again. */
const evicted = new Map<number, number>()
/** Message of the first uncaptured error of the device, which the next `download` throws. */
let failure: string | undefined
/** Command encoder of the queued kernels, if there are any. */
let encoder: GPUCommandEncoder | undefined
/** The compute pass that collects the queued kernels. */
let pass: GPUComputePassEncoder | undefined
/** Number of kernels in the open pass. */
let queued = 0
/** Number of queued kernels after which the pass is submitted. */
const MAX_QUEUED = 256
/** Buffers that left the pool. They are destroyed after the passes that may still use them are submitted. */
const doomed: GPUBuffer[] = []
let doomedBytes = 0
const MAX_DOOMED_BYTES = 1 << 28
/** Parameters of all queued passes. Each pass binds its part of the one buffer `metaBuffer` by an offset. */
let metaHost = new Int32Array(1 << 16)
let metaBuffer: GPUBuffer | undefined
let metaUsed = 0
const metaOffset = new Uint32Array(1)
/** Parts of the meta buffer start at multiples of the default `minStorageBufferOffsetAlignment`, which every device accepts. */
const META_ALIGNMENT = 256
/** Compiled kernels by signature. */
const pipelines = new Map<string, GPUComputePipeline>()
/** Bind group layouts by the access pattern of their buffers. */
const layouts = new Map<string, GPUBindGroupLayout>()
/** Bind groups of the meta buffer by the size of the part that a kernel sees. */
const metaGroups = new Map<number, GPUBindGroup>()
/** Number of bind groups of a pipeline: one for the meta buffer and `GROUPS - 1` for the other buffers. */
const GROUPS = 4
/**
 * Bind groups of a buffer on its own, read-only and writable, and the keys in `shared` of those it is part of.
 * They are created once and live as long as the buffer, which keeps coming back from the pool.
 */
interface Bound {
  id: number
  alone: (GPUBindGroup | undefined)[]
  keys: string[]
}
/** The bind groups of each buffer. */
const bound = new Map<GPUBuffer, Bound>()
/** Bind groups of more than one buffer by access pattern and buffer numbers. */
const shared = new Map<string, GPUBindGroup>()
/** Number of shared bind groups after which the cache starts anew. */
const MAX_SHARED = 1 << 14
/** Number of buffers that got an id for the keys of `shared`. */
let bufferCount = 0
/** Pipeline and bind groups that the open pass has set last. */
let setPipeline: GPUComputePipeline | undefined
const setGroups: (GPUBindGroup | undefined)[] = []
/** Mappable buffers for reading back, by size. */
const staging = new Map<number, GPUBuffer[]>()
/** Largest staging buffer that is kept. */
const MAX_STAGING_BYTES = 1 << 16
/** Statistics: bytes of all buffers of tensors and of the pool, their peak, and the number of kernels run. */
const counters = { allocatedBytes: 0, peakBytes: 0, kernels: 0 }

/** Memory of a tensor: a buffer of the WebGPU device or a block of the memory of the CPU backend. */
export type Buffer = GPUBuffer | Block

/** Options of `init`: the backend and its WebGPU device, and the pool of `CpuOptions`. */
export interface InitOptions extends CpuOptions {
  /** Existing device to use. Its limits decide the largest tensor. */
  device?: GPUDevice
  /** Entry point to WebGPU. Defaults to `navigator.gpu`, or the `webgpu` npm package under Node. */
  gpu?: GPU
  /**
   * Where the kernels run: `'gpu'` on the fastest WebGPU adapter, `'cpu'` as WebAssembly on the calling thread,
   * `'software'` on the software adapter of the WebGPU implementation (SwiftShader in Chromium and Electron),
   * which runs the WebGPU kernels without a GPU but far slower than `'cpu'`.
   */
  backend?: 'gpu' | 'cpu' | 'software'
}

/**
 * Start the backend. Must be awaited once before any tensor is created.
 *
 * By default the kernels run on the WebGPU device with the highest performance: that of `navigator.gpu` in a browser,
 * and of the `webgpu` npm package (Dawn) under Node. A running backend is kept: further calls return the same device,
 * and while the CPU backend runs it stays, whatever `options.backend` says, until `destroy`. Asking for `'cpu'` while a
 * device exists destroys the device and the tensors on it.
 *
 * @param options - Backend, device and pool limit, see `InitOptions`.
 * @returns The WebGPU device, or undefined for the CPU backend.
 * @throws If WebGPU or the requested adapter is not available.
 */
export async function init(options: InitOptions = {}): Promise<GPUDevice | undefined> {
  if ((options.backend === 'cpu' && device) || (options.backend === 'gpu' && cpu.active())) destroy()
  if (options.backend === 'cpu' || cpu.active()) return void (await cpu.init(options))
  if (options.poolLimit !== undefined) poolLimit = options.poolLimit
  if (options.device) {
    device = options.device
    return device
  }
  if (device) return device
  let gpu = options.gpu ?? (globalThis.navigator as Navigator | undefined)?.gpu
  if (!gpu) {
    if (!isNode) throw new Error("WebGPU is not available here. `init({ backend: 'cpu' })` runs without it.")
    const dawn = await import('webgpu')
    Object.assign(globalThis, dawn.globals)
    gpu = dawn.create([]) as GPU
    Object.defineProperty(globalThis.navigator, 'gpu', { value: gpu, configurable: true })
    // Dawn crashes when the process ends while the device still has buffers or queued work
    process.once('exit', destroy)
  }
  instance = gpu
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance', forceFallbackAdapter: options.backend === 'software' })
  if (!adapter) throw new Error(`No WebGPU ${options.backend ?? 'gpu'} adapter available`)
  const limits = adapter.limits
  device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: limits.maxBufferSize,
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxStorageBuffersPerShaderStage: Math.min(limits.maxStorageBuffersPerShaderStage, 16),
      maxComputeInvocationsPerWorkgroup: WORKGROUP,
      maxComputeWorkgroupSizeX: WORKGROUP,
    },
  })
  device.addEventListener('uncapturederror', (event) => void (failure ??= (event as GPUUncapturedErrorEvent).error.message))
  return device
}

/**
 * Release the device, or the memory of the CPU backend, with all pooled buffers and caches. Tensors of the
 * backend become invalid; `init` starts a new one.
 */
export function destroy(): void {
  if (cpu.active()) return cpu.destroy()
  flush()
  for (const buffers of [...pool.values(), ...staging.values()]) buffers.forEach((b) => b.destroy())
  pool.clear()
  idle.clear()
  current = new WeakSet()
  staging.clear()
  for (const cache of [evicted, pipelines, layouts, metaGroups, bound, shared]) cache.clear()
  metaBuffer?.destroy()
  metaBuffer = undefined
  pooledBytes = counters.allocatedBytes = 0
  device?.destroy()
  device = undefined
  failure = undefined
}

/**
 * The WebGPU device of the backend, e.g. to share it with another library.
 *
 * @throws If `init` has not been awaited, or on the CPU backend.
 */
export function getDevice(): GPUDevice {
  if (cpu.active()) throw new Error('not implemented on the cpu backend: use of the WebGPU device')
  if (!device) throw new Error('The compute backend is not initialised: `await init()` first')
  return device
}

/** Which backend runs the kernels. */
export const backend = (): 'gpu' | 'cpu' => (cpu.active() ? 'cpu' : 'gpu')


/** A cache that starts anew with each device or start of the CPU backend, as the tensors in it do not outlive it. */
export function perDevice<T>(create: () => T): () => T {
  const caches = new WeakMap<object, T>()
  return () => {
    const session = cpu.active() ?? getDevice()
    let cache = caches.get(session)
    if (!cache) caches.set(session, (cache = create()))
    return cache
  }
}

/** Resolves when all queued kernels have run. */
export async function sync(): Promise<void> {
  if (cpu.active()) return cpu.sync()
  flush()
  await getDevice().queue.onSubmittedWorkDone()
}

/** `bytes` rounded up to a multiple of `multiple`, and at least `multiple`. */
const roundUp = (bytes: number, multiple = 16): number => Math.max(multiple, Math.ceil(bytes / multiple) * multiple)

/**
 * Submit the queued kernels.
 *
 * Kernels are collected in one compute pass and submitted together, at the latest when the current JavaScript
 * task ends or values are read back.
 */
export function flush(): void {
  submit()
}

/** Append the staging copy to the queued work so each read needs only one submission. */
export function copyToHost(source: GPUBuffer, offset: number, target: GPUBuffer, bytes: number): void {
  submit(commands => commands.copyBufferToBuffer(source, offset, target, 0, bytes))
}

function submit(append?: (commands: GPUCommandEncoder) => void): void {
  if (device && (encoder || append)) {
    const commands = encoder ?? device.createCommandEncoder()
    if (pass) {
      pass.end()
      device.queue.writeBuffer(metaBuffer!, 0, metaHost.buffer, 0, metaUsed)
    }
    append?.(commands)
    device.queue.submit([commands.finish()])
  }
  encoder = pass = setPipeline = undefined
  setGroups.length = queued = metaUsed = doomedBytes = 0
  for (const buffer of doomed) buffer.destroy()
  doomed.length = 0
}

/** New buffer of the device for a tensor, counted in the statistics. */
function create(size: number): GPUBuffer {
  counters.allocatedBytes += size
  counters.peakBytes = Math.max(counters.peakBytes, counters.allocatedBytes)
  if (evicted.get(size)) {
    evicted.set(size, evicted.get(size)! - 1)
    poolLimit += size
  }
  const buffer = getDevice().createBuffer({ size, usage: USAGE })
  current.add(buffer)
  return buffer
}

/**
 * Memory for a tensor of at least `bytes`, from the pool if it has a buffer of the size. The contents are undefined.
 *
 * @param bytes - Number of bytes needed. The WebGPU backend rounds up to a multiple of 16.
 */
export function acquire(bytes: number): Buffer {
  if (cpu.active()) return cpu.acquire(bytes)
  const size = roundUp(bytes)
  const free = pool.get(size)
  const buffer = free?.pop()
  if (!buffer) return create(size)
  idle.delete(buffer)
  pooledBytes -= size
  return buffer
}

/**
 * Bytes of the buffers of all tensors and of the pool, their peak, and the number of kernels run.
 *
 * @param reset - Start the peak and the count of kernels anew.
 * @returns `allocatedBytes` (tensors and pool), `peakBytes`, `kernels` and `pooledBytes`.
 */
export function statistics(reset = false): typeof counters & { pooledBytes: number } {
  if (cpu.active()) return cpu.statistics(reset)
  const result = { ...counters, pooledBytes }
  if (reset) Object.assign(counters, { peakBytes: counters.allocatedBytes, kernels: 0 })
  return result
}

/** Drop the bind groups of a buffer that leaves the device. */
function unbind(buffer: GPUBuffer): void {
  for (const key of bound.get(buffer)?.keys ?? []) shared.delete(key)
  bound.delete(buffer)
}

/**
 * Let go of a buffer that another library created on the device and tensors used.
 * the queued kernels that read it are submitted before its owner reuses or destroys it.
 */
export function handBack(buffer: GPUBuffer): void {
  flush()
  unbind(buffer)
}

/** Return a buffer to the pool. Above the limit of the pool, the buffers that were not used for the longest time go. */
export function release(buffer: Buffer): void {
  if (buffer instanceof cpu.Block) return cpu.release(buffer)
  if (!device || !current.has(buffer)) return
  if (!pool.get(buffer.size)?.push(buffer)) pool.set(buffer.size, [buffer])
  idle.add(buffer)
  pooledBytes += buffer.size
  for (const oldest of idle) {
    if (pooledBytes <= poolLimit) break
    pool.get(oldest.size)!.shift()
    idle.delete(oldest)
    pooledBytes -= oldest.size
    counters.allocatedBytes -= oldest.size
    evicted.set(oldest.size, (evicted.get(oldest.size) ?? 0) + 1)
    unbind(oldest)
    doomed.push(oldest)
    doomedBytes += oldest.size
  }
  if (doomedBytes > MAX_DOOMED_BYTES) flush()
}

/** Host arrays that can be uploaded. */
export type TypedArray = Float32Array | Int32Array | Uint32Array

/** New buffer with `data`. It does not come from the pool, as queued kernels may still read a pooled buffer. */
export function upload(data: TypedArray): Buffer {
  if (cpu.active()) return cpu.upload(data)
  const buffer = create(roundUp(data.byteLength))
  getDevice().queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength)
  return buffer
}

/**
 * The bytes of a block of the CPU backend in place, which are those of the queued kernels after `sync`. The view is
 * only valid until memory is acquired, which may move a memory that is not shared.
 */
export const view = cpu.view

/**
 * Read `bytes` bytes of a buffer from `byteOffset` on back to the host, after the queued kernels have run.
 *
 * @returns A copy of the bytes.
 * @throws If a kernel failed on the device since the last read.
 */
export async function download(buffer: Buffer, byteOffset: number, bytes: number): Promise<ArrayBuffer> {
  if (buffer instanceof cpu.Block) return cpu.download(buffer, byteOffset, bytes)
  const dev = getDevice()
  // small staging buffers are kept, as creating one takes longer than the read itself
  const size = roundUp(bytes, 1024)
  const target = staging.get(size)?.pop() ?? dev.createBuffer({ size, usage: 0x01 | 0x08 }) // MAP_READ | COPY_DST
  copyToHost(buffer, byteOffset, target, Math.ceil(bytes / 4) * 4)
  await target.mapAsync(0x01)
  const result = target.getMappedRange().slice(0, bytes)
  // a staging buffer is only kept for the device that is still in use
  if (size > MAX_STAGING_BYTES || dev !== device) {
    target.destroy()
  } else {
    target.unmap()
    if (!staging.get(size)?.push(target)) staging.set(size, [target])
  }
  if (failure) {
    const message = failure
    failure = undefined
    throw new Error(`WebGPU error: ${message}`)
  }
  return result
}

/** A buffer of a kernel. */
export interface Binding {
  /** The memory to bind. */
  buffer: Buffer
  /** Whether the kernel writes to it. Bound read-only otherwise. */
  write?: boolean
}
/** A binding of the WebGPU backend. */
type GPUBinding = Binding & { buffer: GPUBuffer }

/** Access pattern of bindings: `w` per writable and `r` per read-only buffer. */
const pattern = (bindings: GPUBinding[]): string => bindings.map((b) => (b.write ? 'w' : 'r')).join('')

/** Layout of a bind group with one storage buffer per letter of `access`: `r` read-only, `w` writable, `m` the meta buffer. */
function layoutOf(access: string): GPUBindGroupLayout {
  let layout = layouts.get(access)
  if (!layout) {
    layout = getDevice().createBindGroupLayout({
      entries: [...access].map((kind, binding) => ({
        binding,
        visibility: 0x4, // COMPUTE
        buffer: { type: kind === 'w' ? 'storage' : 'read-only-storage', hasDynamicOffset: kind === 'm' },
      })),
    })
    layouts.set(access, layout)
  }
  return layout
}

/** The entry of `bound` of a buffer, created with the next id if needed. */
function boundOf(buffer: GPUBuffer): Bound {
  let entry = bound.get(buffer)
  if (!entry) bound.set(buffer, (entry = { id: bufferCount++, alone: [], keys: [] }))
  return entry
}

/** The bind group of `bindings`, which is kept for the next kernel that binds the same buffers. */
function groupOf(bindings: GPUBinding[]): GPUBindGroup {
  const create = (): GPUBindGroup =>
    getDevice().createBindGroup({
      layout: layoutOf(pattern(bindings)),
      entries: bindings.map((b, binding) => ({ binding, resource: { buffer: b.buffer } })),
    })
  if (bindings.length === 1) return (boundOf(bindings[0].buffer).alone[Number(!!bindings[0].write)] ??= create())
  const key = pattern(bindings) + bindings.map((b) => boundOf(b.buffer).id)
  let group = shared.get(key)
  if (!group) {
    if (shared.size >= MAX_SHARED) {
      shared.clear()
      for (const entry of bound.values()) entry.keys.length = 0
    }
    shared.set(key, (group = create()))
    for (const b of bindings) boundOf(b.buffer).keys.push(key)
  }
  return group
}

/** The first buffers of a kernel get a bind group each, which needs no new bind group whatever they are combined with. */
const split = (bindings: GPUBinding[]): GPUBinding[][] =>
  [bindings.slice(0, 1), bindings.slice(1, 2), bindings.slice(2)].slice(0, GROUPS - 1).filter((part) => part.length)

/** The pipeline of the kernel `key` for `bindings`, compiled on first use from `wgsl()`. */
function pipelineOf(key: string, wgsl: () => string, bindings: GPUBinding[]): GPUComputePipeline {
  const signature = `${key}|${pattern(bindings)}`
  let pipeline = pipelines.get(signature)
  if (!pipeline) {
    // kernels number their buffers as bindings of group 0, the pipeline spreads them over the groups of `split`
    const code = wgsl().replace(/@group\(0\) @binding\((\d+)\)/g, (_, binding) => {
      const k = Number(binding)
      return `@group(${Math.min(k, GROUPS - 1)}) @binding(${Math.max(0, k - GROUPS + 1)})`
    })
    pipeline = getDevice().createComputePipeline({
      layout: getDevice().createPipelineLayout({ bindGroupLayouts: ['m', ...split(bindings).map(pattern)].map(layoutOf) }),
      compute: { module: getDevice().createShaderModule({ code, label: signature }), entryPoint: 'main' },
    })
    pipelines.set(signature, pipeline)
  }
  return pipeline
}

/** Reserve the part of the meta buffer for `meta` and return its bind group. Its offset is `metaUsed`. */
function metaGroupOf(meta: Int32Array, bytes: number): GPUBindGroup {
  const dev = getDevice()
  if (metaUsed + bytes > metaHost.byteLength) flush()
  if (bytes > metaHost.byteLength || !metaBuffer) {
    metaHost = new Int32Array(Math.max(metaHost.length, bytes / 4))
    metaBuffer?.destroy()
    metaBuffer = dev.createBuffer({ size: metaHost.byteLength, usage: USAGE })
    metaGroups.clear()
  }
  metaHost.set(meta, metaUsed / 4)
  let group = metaGroups.get(bytes)
  if (!group) {
    group = dev.createBindGroup({ layout: layoutOf('m'), entries: [{ binding: 0, resource: { buffer: metaBuffer, size: bytes } }] })
    metaGroups.set(bytes, group)
  }
  return group
}

/** The declared kernels by name: the combinations of parameters that exist, and the WGSL of one. */
export const families = new Map<string, { variants: readonly (readonly unknown[])[]; wgsl: unknown }>()

/** All combinations of one value of each of `axes`. */
export function product<const A extends readonly (readonly unknown[])[]>(...axes: A): { -readonly [K in keyof A]: A[K][number] }[] {
  return axes.reduce<unknown[][]>((all, axis) => all.flatMap((head) => axis.map((value) => [...head, value])), [[]]) as { -readonly [K in keyof A]: A[K][number] }[]
}

/**
 * Declare the kernels `name:parameters` by their WGSL, one for each of `variants`. The build of the CPU backend
 * translates exactly these. Returns a function that gives the key and the WGSL of a kernel, the first two
 * arguments of `run`.
 */
export function defineKernels<P extends readonly unknown[]>(name: string, variants: readonly P[], wgsl: (...parameters: P) => string): (...parameters: P) => [key: string, wgsl: () => string] {
  families.set(name, { variants, wgsl })
  return (...parameters) => [[name, ...parameters].join(':'), () => wgsl(...parameters)]
}

/**
 * Run a compute kernel once per element.
 *
 * The shader finds its linear element index `i` with `kernelHead` and gets `meta` as the read-only `array<i32>` at
 * binding 0. `bindings` follow from binding 1 on. `work` is the number of inner loop iterations of an element,
 * by which the CPU backend divides the elements among its threads.
 */
export function run(key: string, wgsl: () => string, meta: Int32Array, buffers: Binding[], count: number, work = 1): void {
  if (count === 0) return
  if (cpu.active()) return cpu.run(key, meta, buffers.map((b) => b.buffer as Block), count, work)
  const bindings = buffers as GPUBinding[]
  const dev = getDevice()
  const pipeline = pipelineOf(key, wgsl, bindings)
  const groups = Math.ceil(count / WORKGROUP)
  const groupsX = Math.min(groups, MAX_ROW_GROUPS)
  meta[0] = count
  meta[1] = groupsX * WORKGROUP
  const metaBytes = roundUp(meta.byteLength, META_ALIGNMENT)
  const metaGroup = metaGroupOf(meta, metaBytes)
  if (!pass) {
    encoder = dev.createCommandEncoder()
    pass = encoder.beginComputePass()
    queueMicrotask(flush)
  }
  metaOffset[0] = metaUsed
  metaUsed += metaBytes
  if (setPipeline !== pipeline) pass.setPipeline((setPipeline = pipeline))
  pass.setBindGroup(0, metaGroup, metaOffset, 0, 1)
  split(bindings).forEach((part, k) => {
    const group = groupOf(part)
    if (setGroups[k] !== group) pass!.setBindGroup(k + 1, (setGroups[k] = group))
  })
  pass.dispatchWorkgroups(groupsX, Math.ceil(groups / groupsX))
  counters.kernels++
  if (++queued >= MAX_QUEUED) flush()
}

/** Number of leading meta entries reserved by `run` (element count and row width). */
export const META_HEADER = 2

/** WGSL declaring the meta buffer and the entry point up to the element index `i`. */
export const kernelHead = (declarations: string): string => `
@group(0) @binding(0) var<storage, read> M: array<i32>;
${declarations}
@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x) + i32(gid.y) * M[1];
  if (i >= M[0]) { return; }
`
