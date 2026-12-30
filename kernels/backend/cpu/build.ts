/**
 * Builds the WebAssembly kernels of the CPU backend: `npm run build:kernels`.
 *
 * The element-wise kernels are generated from the table of `tensor/map.ts`, one per operation and combination of
 * dtypes its WGSL is defined for, and the kernels that the modules of the package declare from their WGSL. Both
 * are compiled with the other kernels in `kernels/` by AssemblyScript. The binary is written as base64 to
 * `wasm.ts`, so that it loads wherever the package does.
 */
import { execFileSync } from 'node:child_process'
import { readFileSync, rmSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { bytesOf, wgslCast } from '../../tensor/dtype.ts'
import type { DType } from '../../tensor/dtype.ts'
import { PRELUDE, specs } from '../../tensor/map.ts'
import '../../tensor/index.ts'
import { families } from '../device.ts'
import { Translator } from './translate.ts'

const DTYPES: DType[] = ['bool', 'int32', 'float32', 'complex64']
const LANES = { bool: 'u32', int32: 'i32', float32: 'f32', complex64: 'vec2' } as const
const NAMES = ['a', 'b', 'c']
const here = (file: string): string => fileURLToPath(new URL(file, import.meta.url))

interface Kernel {
  expression: string
  types: DType[]
  out: DType
}

/** The kernels by `name:types`: every operation for every dtype of its inputs, and the casts between all dtypes. */
function kernels(): Map<string, Kernel> {
  const all = new Map<string, Kernel>()
  for (const [name, spec] of Object.entries(specs)) {
    for (const promoted of DTYPES) {
      let domain = promoted
      try {
        if (spec.domain) domain = spec.domain(promoted)
      } catch {
        continue
      }
      const expression = typeof spec.expr === 'string' ? spec.expr : spec.expr[domain]
      if (expression === undefined) continue
      const arity = NAMES.findLastIndex((operand) => new RegExp(`\\b${operand}\\b`).test(expression)) + 1
      const types = spec.inputs ? spec.inputs(domain) : new Array<DType>(Math.max(1, arity)).fill(domain)
      all.set(`${name}:${types}`, { expression, types, out: spec.out ? spec.out(domain) : domain })
    }
  }
  for (const to of DTYPES) for (const from of DTYPES) if (from !== to) all.set(`cast:${to}:${from}`, { expression: wgslCast('a', from, to), types: [from], out: to })
  return all
}

/**
 * AssemblyScript of one kernel: `n` elements from the inputs at `pa`, `pb`, `pc` to `po`, each with a step in
 * bytes. Inputs that are contiguous or constant (step zero, the value repeated to 16 bytes) are read as vectors.
 */
function emit(translator: Translator, id: number, { expression, types, out }: Kernel): string {
  const { lines, result } = translator.scalar(
    expression,
    types.map((type) => LANES[type]),
  )
  const loads = types.map((type, k) => `const ${NAMES[k]} = ${type === 'complex64' ? `v128.load64_zero(p${NAMES[k]})` : `load<${LANES[type]}>(p${NAMES[k]})`}`)
  const store = out === 'complex64' ? `v128.store64_lane(po, ${result.code}, 0)` : `store<${LANES[out]}>(po, ${result.code})`
  const advance = [...types.map((_, k) => `p${NAMES[k]} += s${NAMES[k]}`), 'po += so'].join('\n    ')
  let vector = ''
  const simd = types.every((type) => bytesOf(type) === bytesOf(out))
    ? translator.simd(
        expression,
        types.map((type) => LANES[type]),
      )
    : undefined
  if (simd) {
    const size = bytesOf(out)
    const steps = [...types.map((_, k) => `(s${NAMES[k]} == 0 || s${NAMES[k]} == ${size})`), `so == ${size}`].join(' && ')
    vector = `
  if (${steps}) {
    for (; n >= ${16 / size}; n -= ${16 / size}) {
      ${types.map((_, k) => `const ${NAMES[k]} = v128.load(p${NAMES[k]})`).join('\n      ')}
      v128.store(po, ${simd})
      ${[...types.map((_, k) => `p${NAMES[k]} += s${NAMES[k]} << ${size === 8 ? 1 : 2}`), 'po += 16'].join('\n      ')}
    }
  }`
  }
  return `function k${id}(pa: usize, pb: usize, pc: usize, po: usize, n: i32, sa: usize, sb: usize, sc: usize, so: usize): void {${vector}
  for (; n > 0; n--) {
    ${[...loads, ...lines, store, advance].join('\n    ')}
  }
}`
}

const translator = new Translator(PRELUDE)
const ids: Record<string, [id: number, out: DType]> = {}
const functions: string[] = []
/** Kernels with the same expression and dtypes, e.g. `conj` and `copy` of real values, share a function. */
const emitted = new Map<string, number>()
for (const [key, kernel] of kernels()) {
  try {
    const same = JSON.stringify(kernel)
    if (!emitted.has(same)) emitted.set(same, functions.push(emit(translator, functions.length, kernel)) - 1)
    ids[key] = [emitted.get(same)!, kernel.out]
  } catch (error) {
    console.log(`no kernel for ${key}: ${(error as Error).message}`)
  }
}
/** The declared kernels by key, in the order of their declaration. */
const translated: Record<string, number> = {}
const bodies: string[] = []
for (const [name, family] of families) {
  for (const variant of family.variants) {
    const key = [name, ...variant].join(':')
    try {
      bodies.push(translator.kernel(`g${bodies.length}`, (family.wgsl as (...parameters: unknown[]) => string)(...variant)))
    } catch (error) {
      throw new Error(`${key}: ${(error as Error).message}`)
    }
    translated[key] = bodies.length - 1
  }
}
const cases = (count: number, call: (id: number) => string): string => Array.from({ length: count }, (_, id) => `    case ${id}: ${call(id)}; break`).join('\n')
writeFileSync(
  here('./kernels/generated.ts'),
  `// Generated by ../build.ts from the WGSL of the kernels. Do not edit.
import { arg, dot2, frames, length2, partStart, sign_f32, sign_i32, vcconj, vcdiv, vcmul, vec2, vec3 } from './runtime'

${translator.emitted.join('\n\n')}

${functions.join('\n\n')}

/** Apply the element-wise kernel number \`op\`. */
export function mapInner(op: i32, pa: usize, pb: usize, pc: usize, po: usize, n: i32, sa: usize, sb: usize, sc: usize, so: usize): void {
  switch (op) {
${cases(functions.length, (id) => `k${id}(pa, pb, pc, po, n, sa, sb, sc, so)`)}
  }
}

${bodies.join('\n\n')}

/** Part of the job of the translated kernel whose number, element count and buffers are its arguments. */
export function translated(job: usize, part: i32, parts: i32): void {
  const count = arg(job, 9)
  const from = partStart(count, part, parts)
  const to = partStart(count, part + 1, parts)
  switch (arg(job, 8)) {
${cases(bodies.length, (id) => `g${id}(job, from, to)`)}
  }
}
`,
)
const wasm = here('./kernels/kernels.wasm')
execFileSync(
  process.execPath,
  [
    here('../../../node_modules/assemblyscript/bin/asc.js'),
    here('./kernels/index.ts'),
    ...['-o', wasm, '-O3', '--noAssert', '--runtime', 'stub', '--enable', 'simd', '--importMemory'],
    ...['--initialMemory', '1', '--maximumMemory', '65536', '--disableWarning', '235', ...process.argv.slice(2)],
  ],
  { stdio: 'inherit' },
)
const binary = readFileSync(wasm)
rmSync(wasm)
writeFileSync(
  here('./wasm.ts'),
  `// Generated by build.ts. Do not edit.
import type { DType } from '../../tensor/dtype.ts'

/** Number and result dtype of the element-wise kernels by \`name:types\`. */
export const MAPS: Record<string, [id: number, out: DType]> = ${JSON.stringify(ids)}

/** Number of the kernels that are translated from their WGSL by key. */
export const TRANSLATED: Record<string, number> = ${JSON.stringify(translated)}

/** The WebAssembly module of \`kernels/\` as base64. */
export const WASM = '${binary.toString('base64')}'
`,
)
console.log(`${functions.length} element-wise and ${bodies.length} translated kernels, ${binary.length} bytes`)
