/**
 * Gridding of the non-uniform Fourier transform: interpolation of oversampled grids at the samples, and its
 * adjoint, which adds each sample to the grid points around it.
 *
 * The samples are sorted by their first grid point. A thread computes the weights of a chunk of samples once and
 * applies them to every joint image. For the adjoint the grid is cut along its first dimension into slabs that are
 * at least as thick as the kernel is wide: the samples that start in one slab write to this and the next slab
 * only, so all even slabs can be filled at the same time and then all odd ones.
 */
import { arg, partStart, scratch } from './runtime'

const GRID = 8
const POSITIONS = 9
const SAMPLES = 10
const TABLE = 11
const COUNT = 12
const JOINT = 13
const SEPARATE = 14
const RANK = 15
const WIDTH = 16
const BETA = 17
const SIZE = 18
const ADJOINT = 21
const PHASE = 22
const SLABS = 23
const GROUP = 24
const DEGREE = 25
const POLYNOMIALS = 26
const CHUNK = 64
/**
 * Bytes of a sample in the scratch memory: the first grid point and up to 16 weights along each of three
 * dimensions. The weights of the last dimension are stored twice in a row, as factors of complex numbers.
 */
const ENTRY: usize = 16 + 64 + 64 + 128

/**
 * First grid points and weights of the samples `[from, to)` along the last `rank` of three dimensions.
 *
 * The weight of the grid point at distance `d` is `exp(beta * (sqrt(1 - (2 d / width)^2) - 1))`. With `DEGREE`
 * above zero it is evaluated for all grid points at once as polynomials in the position of the sample between
 * two grid points, whose coefficients are in `POLYNOMIALS` with 16 values per power.
 */
function weights(job: usize, from: i32, to: i32): void {
  const rank = arg(job, RANK)
  const width = arg(job, WIDTH)
  const beta = load<f32>(job + (BETA << 2))
  const degree = arg(job, DEGREE)
  const polynomials = <usize>arg(job, POLYNOMIALS)
  const half = <f32>width * 0.5
  let entry = scratch(0)
  for (let q = from; q < to; q++, entry += ENTRY) {
    for (let d = 0; d < 3; d++) {
      const k = d - (3 - rank)
      const weight = entry + 16 + (<usize>d << 6)
      v128.store(weight, f32x4.splat(0))
      v128.store(weight, f32x4.splat(0), 16)
      v128.store(weight, f32x4.splat(0), 32)
      v128.store(weight, f32x4.splat(0), 48)
      if (k < 0) {
        store<i32>(entry + (<usize>d << 2), 0)
        store<f32>(weight, 1)
        continue
      }
      const n = arg(job, SIZE + d)
      const u = load<f32>(<usize>arg(job, POSITIONS) + (<usize>(q * rank + k) << 2))
      const first = <i32>ceil<f32>(u - half)
      store<i32>(entry + (<usize>d << 2), (first + n) % n)
      if (degree) {
        const x = f32x4.splat(2 * (<f32>first - u + half) - 1)
        for (let lanes: usize = 0; lanes < <usize>width << 2; lanes += 16) {
          let value = v128.load(polynomials + (<usize>degree << 6) + lanes)
          for (let j = degree - 1; j >= 0; j--) value = f32x4.add(f32x4.mul(value, x), v128.load(polynomials + (<usize>j << 6) + lanes))
          v128.store(weight + lanes, value)
        }
      } else {
        for (let o = 0; o < width; o++) {
          const z = (<f32>(first + o) - u) / half
          store<f32>(weight + (<usize>o << 2), Mathf.exp(beta * (sqrt<f32>(max<f32>(0, 1 - z * z)) - 1)))
        }
      }
    }
    for (let o = 15; o >= 0; o--) {
      const w = o < width ? load<f32>(entry + 144 + (<usize>o << 2)) : 0
      store<f32>(entry + 144 + (<usize>o << 3), w)
      store<f32>(entry + 144 + (<usize>o << 3), w, 4)
    }
  }
}

/**
 * Interpolate the grid at `grid` at the `n` samples whose weights are in the scratch memory, or add them to it.
 * `values` are the samples for spreading. Interpolated samples are written to `values` at the indices in `order`.
 */
function apply(job: usize, grid: usize, values: usize, order: usize, n: i32, adjoint: bool): void {
  const rank = arg(job, RANK)
  const width = arg(job, WIDTH)
  const nz = arg(job, SIZE)
  const ny = arg(job, SIZE + 1)
  const nx = arg(job, SIZE + 2)
  const line = <usize>nx << 3
  const depth = rank > 2 ? width : 1
  const height = rank > 1 ? width : 1
  // pairs of grid points; beyond an odd width the weight is zero
  const pairs = <usize>((width + 1) >> 1) << 4
  let entry = scratch(0)
  for (let i = 0; i < n; i++, entry += ENTRY) {
    const x0 = load<i32>(entry, 8)
    const wx = entry + 144
    const inside = x0 + width + 1 <= nx
    const value = adjoint ? v128.load64_splat(values + (<usize>i << 3)) : f32x4.splat(0)
    let total = f32x4.splat(0)
    for (let a = 0; a < depth; a++) {
      let z = load<i32>(entry) + a
      if (z >= nz) z -= nz
      const wz = load<f32>(entry + 16 + (<usize>a << 2))
      for (let b = 0; b < height; b++) {
        let y = load<i32>(entry, 4) + b
        if (y >= ny) y -= ny
        const factor = f32x4.splat(wz * load<f32>(entry + 80 + (<usize>b << 2)))
        const row = grid + <usize>(z * ny + y) * line
        const scaled = f32x4.mul(value, factor)
        const p = row + (<usize>x0 << 3)
        let sum = f32x4.splat(0)
        if (!inside) {
          for (let c = 0, x = x0; c < width; c++, x++) {
            if (x >= nx) x -= nx
            const q = row + (<usize>x << 3)
            const w = v128.load64_zero(wx + (<usize>c << 3))
            if (adjoint) v128.store64_lane(q, f32x4.add(v128.load64_zero(q), f32x4.mul(scaled, w)), 0)
            else sum = f32x4.add(sum, f32x4.mul(v128.load64_zero(q), w))
          }
        } else if (pairs != 64) {
          for (let c: usize = 0; c < pairs; c += 16) {
            if (adjoint) v128.store(p + c, f32x4.add(v128.load(p + c), f32x4.mul(scaled, v128.load(wx + c))))
            else sum = f32x4.add(sum, f32x4.mul(v128.load(p + c), v128.load(wx + c)))
          }
        } else if (adjoint) {
          v128.store(p, f32x4.add(v128.load(p), f32x4.mul(scaled, v128.load(wx))))
          v128.store(p, f32x4.add(v128.load(p, 16), f32x4.mul(scaled, v128.load(wx, 16))), 16)
          v128.store(p, f32x4.add(v128.load(p, 32), f32x4.mul(scaled, v128.load(wx, 32))), 32)
          v128.store(p, f32x4.add(v128.load(p, 48), f32x4.mul(scaled, v128.load(wx, 48))), 48)
        } else {
          sum = f32x4.add(
            f32x4.add(f32x4.mul(v128.load(p), v128.load(wx)), f32x4.mul(v128.load(p, 16), v128.load(wx, 16))),
            f32x4.add(f32x4.mul(v128.load(p, 32), v128.load(wx, 32)), f32x4.mul(v128.load(p, 48), v128.load(wx, 48))),
          )
        }
        total = f32x4.add(total, f32x4.mul(sum, factor))
      }
    }
    if (adjoint) continue
    const target = values + (<usize>load<i32>(order + (<usize>i << 2)) << 3)
    store<f32>(target, f32x4.extract_lane(total, 0) + f32x4.extract_lane(total, 2))
    store<f32>(target, f32x4.extract_lane(total, 1) + f32x4.extract_lane(total, 3), 4)
  }
}

/**
 * Interpolation (`ADJOINT` zero) or spreading between the grids at `GRID`, `(separate, joint, *size)`, and the
 * samples at `SAMPLES`, `(separate, joint, count)`. `POSITIONS` holds the sorted positions in grid units.
 *
 * Interpolated samples are written in their original order, given by `TABLE`. For spreading the samples are
 * sorted like the positions, `TABLE` is the first sample of each grid cell, and a job fills the slabs of one
 * `PHASE` for groups of `GROUP` joint images.
 */
export function gridding(job: usize, part: i32, parts: i32): void {
  const count = arg(job, COUNT)
  const joint = arg(job, JOINT)
  const rank = arg(job, RANK)
  const adjoint = arg(job, ADJOINT) != 0
  const points = <usize>arg(job, SIZE) * <usize>arg(job, SIZE + 1) * <usize>arg(job, SIZE + 2)
  const table = <usize>arg(job, TABLE)
  const slabs = arg(job, SLABS)
  const group = arg(job, GROUP)
  const groups = (joint + group - 1) / group
  const units = adjoint ? arg(job, SEPARATE) * groups * (slabs >> 1) : arg(job, SEPARATE) * count
  const end = partStart(units, part + 1, parts)
  for (let unit = partStart(units, part, parts); unit < end; unit++) {
    let from = unit
    let to = end
    let low = 0
    let high = joint
    if (adjoint) {
      const separate = unit / (groups * (slabs >> 1))
      const slab = 2 * (unit % (slabs >> 1)) + arg(job, PHASE)
      const first = arg(job, SIZE + 3 - rank)
      const cells = table + ((<usize>separate * points) << 2)
      from = load<i32>(cells + ((<usize>(<i64>slab * first / slabs) * (points / <usize>first)) << 2))
      to = load<i32>(cells + ((<usize>(<i64>(slab + 1) * first / slabs) * (points / <usize>first)) << 2))
      low = ((unit / (slabs >> 1)) % groups) * group
      high = min(joint, low + group)
    } else {
      unit = end
    }
    for (let q = from; q < to; ) {
      // a chunk of samples of one trajectory
      const separate = q / count
      const stop = min(min(to, q + CHUNK), (separate + 1) * count)
      weights(job, q, stop)
      for (let c = low; c < high; c++) {
        const image = <usize>(separate * joint + c)
        const values = <usize>arg(job, SAMPLES) + ((image * <usize>count) << 3)
        apply(job, <usize>arg(job, GRID) + ((image * points) << 3), adjoint ? values + (<usize>(q - separate * count) << 3) : values, table + (<usize>q << 2), stop - q, adjoint)
      }
      q = stop
    }
  }
}
