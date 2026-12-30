/** The parts of WebAssembly and Web Workers that the CPU backend uses, which the libraries of the compiler leave out. */
declare namespace WebAssembly {
  class Memory {
    constructor(descriptor: { initial: number; maximum?: number; shared?: boolean })
    readonly buffer: ArrayBuffer | SharedArrayBuffer
    grow(pages: number): number
  }
  class Module {
    static exports(module: Module): { name: string; kind: string }[]
  }
  class Instance {
    constructor(module: Module, imports?: Record<string, Record<string, unknown>>)
    readonly exports: Record<string, unknown>
  }
  function compile(bytes: Uint8Array): Promise<Module>
}

declare class Worker {
  constructor(url: string)
  onmessage: ((event: { data: unknown }) => void) | null
  postMessage(message: unknown): void
  terminate(): void
}
