/** Reordering of tensor elements described by a pattern with named axes. */
import type { Tensor } from './tensor.ts'

/** One dimension of a side of a pattern. */
interface Group {
  /** Names of the axes that the dimension consists of. None for an anonymous axis `1`. */
  axes: string[]
  /** Written in parentheses, i.e. the axes are flattened to one dimension. */
  composite: boolean
}

/** The dimensions of one side of a pattern. */
function parse(side: string): Group[] {
  const groups: Group[] = []
  let open: Group | undefined
  for (const token of side.match(/\(|\)|\.\.\.|[^\s().]+/g) ?? []) {
    if (token === '(') {
      if (open) throw new Error(`Nested parentheses are not allowed: '${side}'`)
      open = { axes: [], composite: true }
    } else if (token === ')') {
      if (!open) throw new Error(`Unbalanced parentheses: '${side}'`)
      groups.push(open)
      open = undefined
    } else if (/^\d+$/.test(token)) {
      if (token !== '1') throw new Error(`Only the anonymous axis 1 is allowed, got ${token}`)
      if (!open) groups.push({ axes: [], composite: true })
    } else if (open) open.axes.push(token)
    else groups.push({ axes: [token], composite: false })
  }
  if (open) throw new Error(`Unbalanced parentheses: '${side}'`)
  return groups
}

/** The axes of each dimension of a side, with `...` replaced by the axes `ellipsis`. */
const expandEllipsis = (groups: Group[], ellipsis: string[]): string[][] =>
  groups.flatMap((group) => {
    if (!group.composite && group.axes[0] === '...') return ellipsis.map((axis) => [axis])
    return [group.axes.flatMap((axis) => (axis === '...' ? ellipsis : [axis]))]
  })

/**
 * Rearrange the dimensions of `x` as described by `pattern`, following `einops.rearrange`.
 *
 * A pattern such as `'batch (phase k1) k0 -> phase batch k1 k0'` names the dimensions of the input and of the output.
 * Axes in parentheses are flattened to one dimension, `...` stands for any number of dimensions and `1` for a dimension
 * of size one. Both sides have to use the same axes: this includes transposing, reshaping, squeezing and unsqueezing,
 * but not repeating or reducing.
 *
 * @param x - Tensor to rearrange.
 * @param pattern - The pattern, `input -> output`.
 * @param sizes - Sizes of axes that cannot be inferred when a dimension is split.
 * @returns The rearranged tensor, a view where no copy is needed.
 * @throws If the pattern is malformed or does not match the shape of `x`.
 */
export function rearrange(x: Tensor, pattern: string, sizes: Readonly<Record<string, number>> = {}): Tensor {
  const sides = pattern.split('->')
  if (sides.length !== 2) throw new Error(`pattern should match (.+)->(.+) but got ${pattern}.`)
  const [left, right] = sides.map(parse)
  if (left.some((group) => group.composite && group.axes.includes('...'))) {
    throw new Error(`An ellipsis in parentheses is not allowed on the left side: '${pattern}'`)
  }
  const hasEllipsis = left.some((group) => group.axes[0] === '...')
  const ellipsisRank = x.rank - left.length + 1
  if (hasEllipsis ? ellipsisRank < 0 : x.rank !== left.length) {
    throw new Error(`Shape [${x.shape}] does not match the pattern '${pattern}'`)
  }
  const ellipsis = hasEllipsis ? Array.from({ length: ellipsisRank }, (_, k) => `...${k}`) : []
  const [input, output] = [expandEllipsis(left, ellipsis), expandEllipsis(right, ellipsis)]
  const [inputAxes, outputAxes] = [input.flat(), output.flat()]
  if (new Set(inputAxes).size !== inputAxes.length || new Set(outputAxes).size !== outputAxes.length) {
    throw new Error(`An axis is used more than once on one side of '${pattern}'`)
  }
  if (inputAxes.length !== outputAxes.length || inputAxes.some((axis) => !outputAxes.includes(axis))) {
    throw new Error(`Both sides of '${pattern}' need the same axes`)
  }
  const size = new Map(Object.entries(sizes))
  input.forEach((axes, d) => {
    const unknown = axes.filter((axis) => !size.has(axis))
    const known = axes.reduce((product, axis) => product * (size.get(axis) ?? 1), 1)
    if (unknown.length > 1) throw new Error(`Sizes of the axes ${unknown.join(', ')} cannot be inferred`)
    if (unknown.length === 1) size.set(unknown[0], x.shape[d] / known)
    else if (known !== x.shape[d]) throw new Error(`Shape [${x.shape}] does not match the pattern '${pattern}'`)
  })
  const elementary = inputAxes.map((axis) => size.get(axis)!)
  const final = output.map((axes) => axes.reduce((product, axis) => product * size.get(axis)!, 1))
  const order = outputAxes.map((axis) => inputAxes.indexOf(axis))
  return x.reshape(elementary).permute(order).reshape(final)
}
