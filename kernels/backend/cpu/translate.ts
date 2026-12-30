/**
 * Translation of the WGSL of the kernels to AssemblyScript.
 *
 * Kernels are written once, in WGSL. `kernel` turns a whole kernel into a function that computes a range of its
 * elements: the declarations before its buffers (constants, aliases, structs and functions) are translated once
 * for all kernels that share them, the buffers become pointers and the body of `main` the body of a loop over the
 * element index `i`. `scalar` translates one expression of an element-wise kernel, and `simd` gives it on 128 bit
 * vectors of four elements where all its operations exist there.
 *
 * The subset of WGSL is the one the package uses: `let`, `var`, assignments, `if`, `for`, `while`, `break`,
 * `continue`, `return`, scalars, `vec2<f32>` and `vec3<f32>`, arrays of fixed size and structs. A vector is a
 * `v128` whose unused lanes hold anything; arrays and structs live in the scratch memory of the thread.
 */

type Node =
  | { kind: 'number'; text: string }
  | { kind: 'name'; name: string }
  | { kind: 'member'; of: Node; field: string }
  | { kind: 'index'; of: Node; index: Node }
  | { kind: 'unary'; op: string; of: Node }
  | { kind: 'binary'; op: string; left: Node; right: Node }
  | { kind: 'call'; name: string; args: Node[] }
type Statement =
  | { kind: 'declare'; constant: boolean; name: string; type?: string; value?: Node }
  | { kind: 'assign'; target: Node; op: string; value: Node }
  | { kind: 'if'; condition: Node; body: Statement[]; otherwise?: Statement[] }
  | { kind: 'loop'; init?: Statement; condition: Node; update?: Statement; body: Statement[] }
  | { kind: 'jump'; word: string }
  | { kind: 'return'; value?: Node }
  | { kind: 'call'; value: Node }
/** A parsed function. */
interface FunctionSource {
  name: string
  parameters: [name: string, type: string][]
  result?: string
  body: Statement[]
}
/** The parsed declarations of a piece of WGSL. */
interface Source {
  constants: [name: string, value: Node][]
  aliases: [name: string, type: string][]
  structs: [name: string, fields: [name: string, type: string][]][]
  functions: FunctionSource[]
  buffers: { name: string; element: string; binding: number }[]
}

/** `f32`, `i32`, `u32`, `bool`, `vec2`, `vec3`, `bvec2`, `bvec3`, `element[length]` or the name of a struct. */
type Type = string
/**
 * A value in AssemblyScript. `code` is its expression, or its address if it is an array or a struct. `address` is
 * set if it lives in memory, `variable` if `code` is a local that can be assigned, `literal` if it is a number
 * whose type follows the other operand, `elements` if it is a new array, and `fresh` if nothing else refers to it.
 */
interface Value {
  type: Type
  code: string
  address?: string
  variable?: boolean
  literal?: boolean
  elements?: Value[]
  fresh?: boolean
}
/** The values that names refer to. */
type Scope = Map<string, Value>
/** A translated function. */
interface Callable {
  name: string
  parameters: Type[]
  result?: Type
  /** Whether it needs memory for arrays and structs, which it gets as its last argument. */
  frame: boolean
}
/** What the declarations of a kernel define. */
interface Library {
  prefix: string
  aliases: Map<string, Type>
  structs: Map<string, { size: number; fields: Map<string, { type: Type; offset: number }> }>
  scope: Scope
  functions: Map<string, Callable>
}
/** State of the function that is translated. */
interface Context {
  library: Library
  lines: string[]
  /** Bytes of the arrays and structs of the function. */
  frame: { size: number; used: boolean }
  result?: Type
  /** Number of loops around the statement, or undefined outside of `main`. */
  loops?: number
}

/** One token of WGSL, after optional white space. */
const TOKEN =
  /\s*(vec[234]<\w+>|bitcast<\w+>|array<(?:[^<>]|<[^<>]*>)*>|var<[^>]*>|(?:\d+\.\d*|\.\d+)(?:e[-+]?\d+)?|\d+e[-+]?\d+|0x[0-9a-f]+u?|\d+u?|[A-Za-z_]\w*|->|&&|\|\||<<|>>|[<>=!]=|\+\+|--|[-+*/]=|[-+*/%<>!&|^().,;{}:=@[\]])/y
/** Binding strength of the binary operators. */
const PRECEDENCE: Record<string, number> = { '||': 1, '&&': 2, '|': 3, '^': 3, '&': 4, '==': 5, '!=': 5, '<': 6, '<=': 6, '>': 6, '>=': 6, '<<': 7, '>>': 7, '+': 8, '-': 8, '*': 9, '/': 9, '%': 9 }
const ARITHMETIC: Record<string, string> = { '+': 'add', '-': 'sub', '*': 'mul', '/': 'div' }
const SCALARS = ['f32', 'i32', 'u32', 'bool']
const MATH = ['exp', 'log', 'log2', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'pow', 'atan2']
const GENERIC = ['abs', 'max', 'min', 'floor', 'ceil', 'sqrt', 'trunc']
/** Position of the pointers of the meta buffer and the other buffers in the record of a job, by binding. */
const POINTERS = 10
/** Number of components of a vector type, zero for other types. */
const lanesOf = (type: Type): number => Number(/^b?vec(\d)$/.exec(type)?.[1] ?? 0)
/** Whether a type is an array or a struct, which lives in memory. */
const isAggregate = (type: Type): boolean => !SCALARS.includes(type) && !lanesOf(type)
/** The AssemblyScript type of a value of a WGSL type. */
const asType = (type: Type): string => (lanesOf(type) ? 'v128' : isAggregate(type) ? 'usize' : type)

/** Parser of the subset of WGSL that the kernels use. */
class Parser {
  private readonly tokens: string[] = []
  private at = 0
  constructor(source: string) {
    const text = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, ' ').trimEnd()
    TOKEN.lastIndex = 0
    let end = 0
    for (let match = TOKEN.exec(text); match; match = TOKEN.exec(text)) {
      this.tokens.push(match[1])
      end = TOKEN.lastIndex
    }
    if (end !== text.length) throw new Error(`Cannot read WGSL at '${text.slice(end, end + 30)}'`)
  }
  get done(): boolean {
    return this.at >= this.tokens.length
  }
  private next(expected?: string): string {
    const token = this.tokens[this.at++]
    if (expected !== undefined && token !== expected) throw new Error(`Expected '${expected}' but got '${token}'`)
    return token
  }
  private accept(token: string): boolean {
    if (this.tokens[this.at] !== token) return false
    this.at++
    return true
  }
  private list<T>(close: string, item: () => T): T[] {
    const items: T[] = []
    while (!this.accept(close)) {
      items.push(item())
      this.accept(',')
    }
    return items
  }
  private primary(): Node {
    const token = this.next()
    let node: Node
    if (token === '(') {
      node = this.expression()
      this.next(')')
    } else if (token === '-' || token === '!') {
      return { kind: 'unary', op: token, of: this.primary() }
    } else if (/^[\d.]/.test(token)) {
      node = { kind: 'number', text: token }
    } else if (this.accept('(')) {
      node = { kind: 'call', name: token, args: this.list(')', () => this.expression()) }
    } else {
      node = { kind: 'name', name: token }
    }
    for (;;) {
      if (this.accept('.')) {
        node = { kind: 'member', of: node, field: this.next() }
      } else if (this.accept('[')) {
        node = { kind: 'index', of: node, index: this.expression() }
        this.next(']')
      } else {
        return node
      }
    }
  }
  expression(level = 0): Node {
    let left = this.primary()
    for (let op = this.tokens[this.at]; PRECEDENCE[op] > level; op = this.tokens[this.at]) {
      this.at++
      left = { kind: 'binary', op, left, right: this.expression(PRECEDENCE[op]) }
    }
    return left
  }
  private block(): Statement[] {
    this.next('{')
    return this.list('}', () => this.statement())
  }
  /** A declaration, an assignment or a call, without the semicolon. */
  private simple(): Statement {
    const word = this.tokens[this.at]
    if (word === 'let' || word === 'var') {
      this.at++
      const name = this.next()
      const type = this.accept(':') ? this.next() : undefined
      return { kind: 'declare', constant: word === 'let', name, type, value: this.accept('=') ? this.expression() : undefined }
    }
    const target = this.expression()
    const op = this.tokens[this.at]
    if (op === '++' || op === '--') {
      this.at++
      return { kind: 'assign', target, op: op[0], value: { kind: 'number', text: '1' } }
    }
    if (op === '=' || /^[-+*/]=$/.test(op)) {
      this.at++
      return { kind: 'assign', target, op: op[0], value: this.expression() }
    }
    return { kind: 'call', value: target }
  }
  private conditional(): Statement {
    const statement: Statement = { kind: 'if', condition: this.expression(), body: this.block() }
    if (this.accept('else')) statement.otherwise = this.accept('if') ? [this.conditional()] : this.block()
    return statement
  }
  private statement(): Statement {
    if (this.accept('if')) return this.conditional()
    if (this.accept('while')) return { kind: 'loop', condition: this.expression(), body: this.block() }
    if (this.accept('for')) {
      this.next('(')
      const init = this.accept(';') ? undefined : this.simple()
      if (init) this.next(';')
      const condition = this.expression()
      this.next(';')
      const update = this.accept(')') ? undefined : this.simple()
      if (update) this.next(')')
      return { kind: 'loop', init, condition, update, body: this.block() }
    }
    let statement: Statement
    const word = this.tokens[this.at]
    if (word === 'break' || word === 'continue') {
      statement = { kind: 'jump', word: this.next() }
    } else if (this.accept('return')) {
      statement = { kind: 'return', value: this.tokens[this.at] === ';' ? undefined : this.expression() }
    } else {
      statement = this.simple()
    }
    this.next(';')
    return statement
  }
  /** All declarations of a module. */
  source(): Source {
    const source: Source = { constants: [], aliases: [], structs: [], functions: [], buffers: [] }
    const typed = (): [string, string] => {
      this.attributes()
      const name = this.next()
      this.next(':')
      return [name, this.next()]
    }
    while (!this.done) {
      const binding = this.attributes()
      const word = this.next()
      const name = this.next()
      if (word === 'struct') {
        this.next('{')
        source.structs.push([name, this.list('}', typed)])
        this.accept(';')
      } else if (word === 'fn') {
        this.next('(')
        const parameters = this.list(')', typed)
        source.functions.push({ name, parameters, result: this.accept('->') ? this.next() : undefined, body: this.block() })
      } else if (word.startsWith('var<')) {
        this.next(':')
        source.buffers.push({ name, element: /^array<(.*)>$/.exec(this.next())![1], binding })
        this.next(';')
      } else {
        if (this.accept(':')) this.next()
        this.next('=')
        if (word === 'alias') source.aliases.push([name, this.next()])
        else if (word === 'const') source.constants.push([name, this.expression()])
        else throw new Error(`Declaration '${word}' is not supported`)
        this.next(';')
      }
    }
    return source
  }
  /** Skip attributes like `@group(0) @binding(1)` and return the number of the binding. */
  private attributes(): number {
    let binding = 0
    while (this.accept('@')) {
      const name = this.next()
      if (!this.accept('(')) continue
      const args = this.list(')', () => this.next())
      if (name === 'binding') binding = Number(args[0])
    }
    return binding
  }
}

/** Translator of kernels and of expressions that use the declarations of `prelude`. */
export class Translator {
  private readonly libraries = new Map<string, Library>()
  private readonly prelude: Library
  private names = 0
  /** AssemblyScript of all declarations that were translated. */
  readonly emitted: string[] = ['let META: usize = 0']

  /**
   * @param prelude - WGSL declarations that expressions translated with `scalar` may use.
   */
  constructor(prelude: string) {
    this.prelude = this.library(prelude)
  }

  /** The declarations of `text`, translated once. */
  private library(text: string): Library {
    text = text.trim()
    let library = this.libraries.get(text)
    if (!library) {
      library = { prefix: `w${this.libraries.size}_`, aliases: new Map(), structs: new Map(), scope: new Map(), functions: new Map() }
      library.scope.set('M', { type: 'i32[]', code: 'META', address: 'META' })
      for (const word of ['true', 'false']) library.scope.set(word, { type: 'bool', code: word })
      this.libraries.set(text, library)
      this.define(library, new Parser(text).source())
    }
    return library
  }

  private define(library: Library, source: Source): void {
    for (const [name, type] of source.aliases) library.aliases.set(name, this.resolve(type, library))
    for (const [name, fields] of source.structs) {
      const struct = { size: 0, fields: new Map<string, { type: Type; offset: number }>() }
      library.structs.set(name, struct)
      for (const [field, token] of fields) {
        const type = this.resolve(token, library)
        struct.fields.set(field, { type, offset: struct.size })
        struct.size += this.size(type, library)
      }
    }
    for (const [name, node] of source.constants) {
      const value = this.lower(node, library.scope, { library, lines: [], frame: { size: 0, used: false } })
      this.emitted.push(`const ${library.prefix}${name}: ${value.type} = ${value.code}`)
      library.scope.set(name, { type: value.type, code: library.prefix + name })
    }
    for (const fn of source.functions) this.emitted.push(this.function(library, fn))
  }

  private resolve(token: string, library: Library): Type {
    const alias = library.aliases.get(token)
    if (alias) return alias
    const vector = /^vec([234])<f32>$/.exec(token)
    if (vector) return `vec${vector[1]}`
    const array = /^array<(.+?)(?:,\s*(\d+))?>$/.exec(token)
    if (array) return `${this.resolve(array[1], library)}[${array[2] ?? ''}]`
    if (SCALARS.includes(token) || library.structs.has(token)) return token
    throw new Error(`Unknown type '${token}'`)
  }

  private isType(token: string, library: Library): boolean {
    return /^(vec[234]<f32>|array<.*>)$/.test(token) || SCALARS.includes(token) || library.aliases.has(token) || library.structs.has(token)
  }

  /** Bytes of a value in memory. */
  private size(type: Type, library: Library): number {
    const array = /^(.*)\[(\d*)\]$/.exec(type)
    if (array) return Number(array[2]) * this.size(array[1], library)
    if (library.structs.has(type)) return library.structs.get(type)!.size
    return { 0: 4, 2: 8, 3: 16, 4: 16 }[lanesOf(type)]!
  }

  /** The value of `type` at `address`. */
  private at(type: Type, address: string): Value {
    if (isAggregate(type)) return { type, code: address, address }
    if (!lanesOf(type)) return { type, code: `load<${type}>(${address})`, address }
    return { type, code: lanesOf(type) === 2 ? `v128.load64_zero(${address})` : `v128.load(${address})`, address }
  }

  /** Statements that write `value` to `address`. */
  private store(address: string, type: Type, value: Value, context: Context): string {
    if (value.elements) {
      if (!value.elements.length) return `memory.fill(${address}, 0, ${this.size(type, context.library)})`
      const element = /^(.*)\[\d*\]$/.exec(type)![1]
      const step = this.size(element, context.library)
      return value.elements.map((item, k) => this.store(`${address} + ${k * step}`, element, this.coerce(item, element), context)).join('\n')
    }
    if (isAggregate(type)) return `memory.copy(${address}, ${value.code}, ${this.size(type, context.library)})`
    if (!lanesOf(type)) return `store<${type}>(${address}, ${value.code})`
    return lanesOf(type) === 2 ? `v128.store64_lane(${address}, ${value.code}, 0)` : `v128.store(${address}, ${value.code})`
  }

  /** Memory for an array or a struct in the frame of the function. */
  private allocate(type: Type, context: Context): Value {
    const address = `(fp + ${context.frame.size})`
    context.frame.size += this.size(type, context.library)
    context.frame.used = true
    return { type, code: address, address }
  }

  /** A number whose type is open takes the type that is expected. */
  private coerce(value: Value, type: Type): Value {
    if (value.type === type || value.elements) return value
    if (value.literal && value.type === 'i32' && (type === 'f32' || type === 'u32')) return { type, code: `${type}(${value.code})` }
    throw new Error(`Got ${value.type} '${value.code}' where ${type} is expected`)
  }

  private zero(type: Type): Value {
    if (isAggregate(type)) return { type, code: '', elements: [] }
    if (lanesOf(type)) return { type, code: 'f32x4.splat(0)' }
    return { type, code: type === 'bool' ? 'false' : `${type}(0)` }
  }

  /** A vector of `lanes` elements from a scalar, or the vector itself. */
  private vector(value: Value, lanes: number): Value {
    if (lanesOf(value.type)) return value
    return { type: `vec${lanes}`, code: `f32x4.splat(${this.coerce(value, 'f32').code})` }
  }

  private binary(op: string, left: Value, right: Value): Value {
    const level = PRECEDENCE[op]
    const compares = level === 5 || level === 6
    const lanes = lanesOf(left.type) || lanesOf(right.type)
    if (!lanes) {
      if (left.literal && !right.literal) left = this.coerce(left, right.type)
      else right = this.coerce(right, left.type)
      const type = compares || level < 3 ? 'bool' : left.type
      if (type === 'f32' && !ARITHMETIC[op]) throw new Error(`'${op}' is not defined for f32`)
      return { type, code: `(${left.code} ${op} ${right.code})`, literal: left.literal && right.literal && !compares }
    }
    const args = `(${this.vector(left, lanes).code}, ${this.vector(right, lanes).code})`
    if (ARITHMETIC[op]) return { type: `vec${lanes}`, code: `f32x4.${ARITHMETIC[op]}${args}` }
    if (level === 5) return { type: `bvec${lanes}`, code: `f32x4.${op === '==' ? 'eq' : 'ne'}${args}` }
    throw new Error(`'${op}' is not defined for vectors`)
  }

  /** A value of the type `name` from `args`: a conversion, a vector from its components, an array, or zero. */
  private construct(type: Type, args: Value[], context: Context): Value {
    if (!args.length) return this.zero(type)
    const lanes = lanesOf(type)
    if (isAggregate(type)) return { type, code: '', elements: args }
    if (!lanes) {
      const [value] = args
      if (value.type === 'bool') return { type, code: type === 'f32' ? `f32(i32(${value.code}))` : `${type}(${value.code})` }
      return { type, code: `${type}(${value.code})` }
    }
    if (args.length === 1 && args[0].type === type) return args[0]
    if (args.length === 1) return this.vector(args[0], lanes)
    const components = args.map((arg) => this.coerce(arg, 'f32').code)
    if (components.length !== lanes) throw new Error(`${type} from ${components.length} components`)
    return { type, code: `vec${lanes}(${components.join(', ')})` }
  }

  private call(name: string, args: Value[], context: Context): Value {
    const { library } = context
    const [a, b, c] = args
    const lanes = Math.max(...args.map((arg) => lanesOf(arg.type)), 0)
    if (name.startsWith('bitcast<')) return { type: name.slice(8, -1), code: `reinterpret<${name.slice(8, -1)}>(${a.code})` }
    if (this.isType(name, library)) return this.construct(this.resolve(name, library), args, context)
    const fn = library.functions.get(name)
    if (fn) {
      const codes = args.map((arg, k) => this.coerce(arg, fn.parameters[k]).code)
      context.frame.used ||= fn.frame
      if (fn.frame) codes.push('sp')
      if (!fn.result || !isAggregate(fn.result)) return { type: fn.result ?? 'void', code: `${fn.name}(${codes.join(', ')})` }
      const result = this.allocate(fn.result, context)
      context.lines.push(`${fn.name}(${[...codes.slice(0, args.length), result.code, ...codes.slice(args.length)].join(', ')})`)
      return { ...result, fresh: true }
    }
    if (name === 'select') {
      const [no, yes] = lanes ? [this.vector(a, lanes), this.vector(b, lanes)] : [a.literal ? this.coerce(a, b.type) : a, this.coerce(b, a.literal ? b.type : a.type)]
      return { type: no.type, code: `select<${asType(no.type)}>(${yes.code}, ${no.code}, ${c.code})` }
    }
    if (name === 'all' || name === 'any') {
      const mask = (1 << lanesOf(a.type)) - 1
      return { type: 'bool', code: `((i32x4.bitmask(${a.code}) & ${mask}) ${name === 'all' ? `== ${mask}` : '!= 0'})` }
    }
    if (name === 'dot' || name === 'length') {
      if (lanes !== 2) throw new Error(`'${name}' is only translated for vec2`)
      return { type: 'f32', code: `${name}2(${args.map((arg) => arg.code).join(', ')})` }
    }
    if (lanes) throw new Error(`'${name}' is not translated for vectors`)
    if (MATH.includes(name) || name === 'round') {
      const codes = args.map((arg) => this.coerce(arg, 'f32').code)
      return { type: 'f32', code: name === 'round' ? `nearest<f32>(${codes})` : `Mathf.${name}(${codes})` }
    }
    const type = args.find((arg) => !arg.literal)?.type ?? a.type
    const codes = args.map((arg) => this.coerce(arg, type).code)
    if (name === 'clamp') return { type, code: `min<${type}>(max<${type}>(${codes[0]}, ${codes[1]}), ${codes[2]})` }
    if (name === 'sign') return { type, code: `sign_${type}(${codes})` }
    if (GENERIC.includes(name)) return { type, code: `${name}<${type}>(${codes})` }
    throw new Error(`Unknown function '${name}'`)
  }

  /** AssemblyScript for `node`. Statements it needs first are added to the lines of `context`. */
  private lower(node: Node, scope: Scope, context: Context): Value {
    if (node.kind === 'number') {
      if (node.text.endsWith('u')) return { type: 'u32', code: `u32(${node.text.slice(0, -1)})` }
      if (/[.e]/.test(node.text) && !node.text.startsWith('0x')) return { type: 'f32', code: `f32(${node.text})` }
      return { type: 'i32', code: node.text, literal: true }
    }
    if (node.kind === 'name') {
      const value = scope.get(node.name)
      if (!value) throw new Error(`Unknown name '${node.name}'`)
      return value
    }
    if (node.kind === 'member') {
      const of = this.lower(node.of, scope, context)
      const field = context.library.structs.get(of.type)?.fields.get(node.field)
      if (field) return this.at(field.type, `(${of.code} + ${field.offset})`)
      const picked = [...node.field].map((letter) => 'xyzw'.indexOf(letter))
      if (!lanesOf(of.type) || picked.some((k) => k < 0 || k >= lanesOf(of.type))) throw new Error(`'${of.type}' has no member '${node.field}'`)
      if (picked.length !== 1) throw new Error(`'${node.field}' picks more than one component`)
      return { type: 'f32', code: `f32x4.extract_lane(${of.code}, ${picked[0]})` }
    }
    if (node.kind === 'index') {
      const of = this.lower(node.of, scope, context)
      const element = /^(.*)\[\d*\]$/.exec(of.type)?.[1]
      const index = this.lower(node.index, scope, context)
      if (!element || !of.address || (index.type !== 'i32' && index.type !== 'u32')) throw new Error(`Cannot index '${of.type}' with '${index.type}'`)
      return this.at(element, `(${of.address} + <usize>${index.code} * ${this.size(element, context.library)})`)
    }
    if (node.kind === 'unary') {
      const of = this.lower(node.of, scope, context)
      if (lanesOf(of.type)) return { type: of.type, code: `f32x4.neg(${of.code})` }
      return { type: of.type, code: `(${node.op}${of.code})`, literal: of.literal }
    }
    if (node.kind === 'binary') return this.binary(node.op, this.lower(node.left, scope, context), this.lower(node.right, scope, context))
    return this.call(
      node.name,
      node.args.map((arg) => this.lower(arg, scope, context)),
      context,
    )
  }

  /** A local with a name of its own, as WGSL may shadow names that AssemblyScript may not. */
  private local(name: string, value: Value, constant: boolean, scope: Scope): string {
    const code = `${name}_${this.names++}`
    scope.set(name, { type: value.type, code, variable: !constant })
    return `${constant ? 'const' : 'let'} ${code}: ${asType(value.type)} = ${value.code}`
  }

  private statement(statement: Statement, scope: Scope, context: Context): string {
    const outer = context.lines
    const lines: string[] = (context.lines = [])
    const { library } = context
    if (statement.kind === 'declare') {
      const type = statement.type && this.resolve(statement.type, library)
      let value = statement.value ? this.lower(statement.value, scope, context) : this.zero(type as Type)
      if (type) value = this.coerce(value, type)
      if (value.literal) value = { type: value.type, code: value.code }
      if (isAggregate(value.type) && value.fresh) {
        scope.set(statement.name, { type: value.type, code: value.code, address: value.address })
      } else if (isAggregate(value.type)) {
        const place = this.allocate(value.type, context)
        lines.push(this.store(place.code, value.type, value, context))
        scope.set(statement.name, place)
      } else {
        lines.push(this.local(statement.name, value, statement.constant, scope))
      }
    } else if (statement.kind === 'assign') {
      const target = this.lower(statement.target, scope, context)
      let value = this.lower(statement.value, scope, context)
      if (statement.op !== '=') value = this.binary(statement.op, target, value)
      value = this.coerce(value, target.type)
      if (target.address) lines.push(this.store(target.address, target.type, value, context))
      else if (target.variable) lines.push(`${target.code} = ${value.code}`)
      else throw new Error(`Cannot assign to '${target.code}'`)
    } else if (statement.kind === 'if') {
      const condition = this.lower(statement.condition, scope, context)
      lines.push(`if (${condition.code}) {\n${this.block(statement.body, scope, context)}\n}`)
      if (statement.otherwise) lines.push(`else {\n${this.block(statement.otherwise, scope, context)}\n}`)
    } else if (statement.kind === 'loop') {
      const inner = new Map(scope)
      const header = [statement.init, statement.update].map((part) => (part ? this.statement(part, inner, context) : ''))
      const condition = this.lower(statement.condition, inner, context).code
      if (lines.length || header.some((part) => part.includes('\n'))) throw new Error('The head of a loop needs statements of its own')
      if (context.loops !== undefined) context.loops++
      lines.push(`for (${header[0]}; ${condition}; ${header[1]}) {\n${this.block(statement.body, inner, context)}\n}`)
      if (context.loops !== undefined) context.loops--
    } else if (statement.kind === 'jump') {
      lines.push(statement.word)
    } else if (statement.kind === 'call') {
      lines.push(this.lower(statement.value, scope, context).code)
    } else if (context.loops !== undefined) {
      if (context.loops) throw new Error('`return` inside a loop of `main` is not supported')
      lines.push('continue')
    } else if (statement.value && context.result) {
      const value = this.coerce(this.lower(statement.value, scope, context), context.result)
      lines.push(isAggregate(context.result) ? `${this.store('ret', context.result, value, context)}\nreturn` : `return ${value.code}`)
    } else {
      lines.push('return')
    }
    context.lines = outer
    return lines.join('\n')
  }

  private block(body: Statement[], scope: Scope, context: Context): string {
    const inner = new Map(scope)
    return body.map((statement) => this.statement(statement, inner, context)).join('\n')
  }

  private function(library: Library, fn: FunctionSource): string {
    const scope = new Map(library.scope)
    const parameters = fn.parameters.map(([name, token]): [string, Type] => [`${name}_${this.names++}`, this.resolve(token, library)])
    parameters.forEach(([code, type], k) => scope.set(fn.parameters[k][0], isAggregate(type) ? { type, code, address: code } : { type, code }))
    const result = fn.result === undefined ? undefined : this.resolve(fn.result, library)
    const context: Context = { library, lines: [], frame: { size: 0, used: false }, result }
    const body = this.block(fn.body, scope, context)
    const callable = { name: library.prefix + fn.name, parameters: parameters.map(([, type]) => type), result, frame: context.frame.used }
    library.functions.set(fn.name, callable)
    const signature = parameters.map(([code, type]) => `${code}: ${asType(type)}`)
    if (result && isAggregate(result)) signature.push('ret: usize')
    if (callable.frame) signature.push('fp: usize')
    const frame = callable.frame ? `const sp = fp + ${context.frame.size}\n` : ''
    return `function ${callable.name}(${signature.join(', ')}): ${result && !isAggregate(result) ? asType(result) : 'void'} {\n${frame}${body}\n}`
  }

  /**
   * AssemblyScript of the kernel `source` as the function `name(job, from, to)`, which computes the elements
   * `[from, to)`. The record of the job holds the pointers of the meta buffer and the buffers from `POINTERS` on.
   */
  kernel(name: string, source: string): string {
    const head = source.search(/@group\(0\) @binding\(0\)/)
    const library = this.library(source.slice(0, head))
    const { buffers, functions } = new Parser(source.slice(head)).source()
    const main = functions.find((fn) => fn.name === 'main')
    const first = main?.body[0]
    if (!main || functions.length !== 1 || first?.kind !== 'declare' || first.name !== 'i' || main.body[1].kind !== 'if') throw new Error('A kernel needs `main` with the head of `kernelHead` after its buffers')
    const scope = new Map(library.scope)
    scope.set('i', { type: 'i32', code: 'i' })
    for (const { name: buffer, element } of buffers) scope.set(buffer, { type: `${this.resolve(element, library)}[]`, code: `p${buffer}`, address: `p${buffer}` })
    const context: Context = { library, lines: [], frame: { size: 0, used: false }, loops: 0 }
    const body = this.block(main.body.slice(2), scope, context)
    const pointers = buffers.map((buffer) => `const p${buffer.name} = <usize>arg(job, ${POINTERS + buffer.binding})`)
    const frame = context.frame.used ? [`const fp = frames()`, `const sp = fp + ${context.frame.size}`] : []
    return `function ${name}(job: usize, from: i32, to: i32): void {\n${[...pointers, 'META = pM', ...frame].join('\n')}\nfor (let i = from; i < to; i++) {\n${body}\n}\n}`
  }

  /**
   * Statements and the expression of the result of `expression`, whose inputs `a`, `b`, `c` have `types`.
   */
  scalar(expression: string, types: Type[]): { lines: string[]; result: Value } {
    const scope = new Map(this.prelude.scope)
    types.forEach((type, k) => scope.set('abc'[k], { type, code: 'abc'[k] }))
    const context: Context = { library: this.prelude, lines: [], frame: { size: 0, used: false } }
    const result = this.lower(new Parser(expression).expression(), scope, context)
    return { lines: context.lines, result: result.literal ? { type: result.type, code: result.code } : result }
  }

  /**
   * `expression` on vectors `a`, `b`, `c` of four elements, or two complex ones, or undefined if an operation
   * has no vector form. Results of comparisons are masks.
   */
  simd(expression: string, types: Type[]): string | undefined {
    type Lanes = 'f32' | 'i32' | 'u32' | 'vec2' | 'mask'
    const scope = new Map<string, Lanes>(types.map((type, k) => ['abc'[k], type as Lanes]))
    const family = (lanes: Lanes): string => (lanes === 'f32' || lanes === 'vec2' ? 'f32x4' : 'i32x4')
    const lower = (node: Node): [Lanes, string] | undefined => {
      if (node.kind === 'number') {
        if (node.text.endsWith('u')) return ['u32', `i32x4.splat(${node.text.slice(0, -1)})`]
        if (/[.e]/.test(node.text)) return ['f32', `f32x4.splat(${node.text})`]
        return ['i32', `i32x4.splat(${node.text})`]
      }
      if (node.kind === 'name') return scope.has(node.name) ? [scope.get(node.name)!, node.name] : undefined
      if (node.kind === 'member' || node.kind === 'index') return undefined
      if (node.kind === 'unary') {
        const of = lower(node.of)
        if (!of || node.op !== '-' || of[0] === 'mask' || of[0] === 'u32') return undefined
        return [of[0], `${family(of[0])}.neg(${of[1]})`]
      }
      if (node.kind === 'binary') {
        const [left, right] = [lower(node.left), lower(node.right)]
        if (!left || !right || left[0] !== right[0] || left[0] === 'mask') return undefined
        const [lanes, pair] = [left[0], `(${left[1]}, ${right[1]})`]
        const compare = { '==': 'eq', '!=': 'ne', '<': 'lt', '<=': 'le', '>': 'gt', '>=': 'ge' }[node.op]
        if (compare && lanes === 'vec2') return undefined
        if (compare) return ['mask', `${family(lanes)}.${compare}${lanes === 'f32' || PRECEDENCE[node.op] === 5 ? '' : lanes === 'i32' ? '_s' : '_u'}${pair}`]
        if (node.op === '&' || node.op === '|') return [lanes, `v128.${node.op === '&' ? 'and' : 'or'}${pair}`]
        const arithmetic = ARITHMETIC[node.op]
        if (!arithmetic || (lanes === 'vec2' && arithmetic !== 'add' && arithmetic !== 'sub') || (family(lanes) === 'i32x4' && arithmetic === 'div')) return undefined
        return [lanes, `${family(lanes)}.${arithmetic}${pair}`]
      }
      const args = node.args.map(lower)
      if (args.some((arg) => !arg)) return undefined
      const [a, b, c] = args as [Lanes, string][]
      const texts = args.map((arg) => arg![1]).join(', ')
      const name = node.name
      if (name === 'u32' && a[0] === 'mask') return ['u32', `v128.and(${a[1]}, i32x4.splat(1))`]
      if (name === 'select' && c[0] === 'mask' && a[0] === b[0]) return [a[0], `v128.bitselect(${b[1]}, ${a[1]}, ${c[1]})`]
      if (name === 'cmul' || name === 'cdiv' || name === 'cconj') return ['vec2', `v${name}(${texts})`]
      if (args.some((arg) => arg![0] !== a[0]) || (a[0] !== 'f32' && a[0] !== 'i32')) return undefined
      if (name === 'clamp') return [a[0], `${family(a[0])}.min${a[0] === 'i32' ? '_s' : ''}(${family(a[0])}.max${a[0] === 'i32' ? '_s' : ''}(${a[1]}, ${b[1]}), ${c[1]})`]
      if (name === 'max' || name === 'min') return [a[0], `${family(a[0])}.${name}${a[0] === 'i32' ? '_s' : ''}(${texts})`]
      // `max` and `min` of WebAssembly return a NaN, as `fmax` and `fmin` of the prelude do
      if (a[0] === 'f32' && (name === 'fmax' || name === 'fmin')) return ['f32', `f32x4.${name.slice(1)}(${texts})`]
      if (name === 'abs') return [a[0], `${family(a[0])}.abs(${texts})`]
      if (a[0] === 'f32' && ['sqrt', 'floor', 'ceil', 'trunc'].includes(name)) return ['f32', `f32x4.${name}(${texts})`]
      if (a[0] === 'f32' && name === 'round') return ['f32', `f32x4.nearest(${texts})`]
      return undefined
    }
    const result = lower(new Parser(expression).expression())
    if (!result || result[0] === 'mask') return undefined
    return result[1]
  }
}
