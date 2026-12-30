import { kernelHead, run } from './backend/device.ts'
import { Tensor, bucketOrder, cat, padOrCrop, sizeOf, tensor, tidy } from './tensor/index.ts'
import type { Shape } from './tensor/index.ts'

/** Requested accuracy of the interpolation, which sets the width of the kernel. */
const TOLERANCE = 1e-6
/** Largest width of the kernel in grid points. */
const MAX_WIDTH = 16
/** Number of joint images, e.g. coils, that one thread of the spreading kernel sums with the same weights. */
const CHUNK = 4

/** Width in grid points and shape parameter of the "exponential of semicircle" kernel of FINUFFT. */
function kernelParameters(oversampling: number): [width: number, beta: number] {
  let width = Math.ceil(-Math.log(TOLERANCE) / (Math.PI * Math.sqrt(1 - 1 / oversampling)))
  if (oversampling === 2) width = Math.ceil(-Math.log10(TOLERANCE / 10))
  width = Math.min(MAX_WIDTH, Math.max(2, width))
  let betaOverWidth = 0.97 * Math.PI * (1 - 1 / (2 * oversampling))
  if (oversampling === 2) betaOverWidth = { 2: 2.2, 3: 2.26, 4: 2.38 }[width] ?? 2.3
  return [width, betaOverWidth * width]
}

/** Smallest even size of the oversampled grid with prime factors up to five. */
function gridSize(n: number, oversampling: number, width: number): number {
  let size = Math.max(Math.ceil(oversampling * n), 2 * width)
  size += size % 2
  const rough = (m: number): boolean => {
    let rest = m
    for (const p of [2, 3, 5]) while (rest % p === 0) rest /= p
    return rest !== 1
  }
  while (rough(size)) size += 2
  return size
}

/** Reciprocal of the Fourier transform of the kernel at the `n` centred modes of a grid of size `m`. */
function deapodization(n: number, m: number, width: number, beta: number): Float32Array {
  const steps = 2000
  const h = width / 2 / steps
  // Simpson's rule on half of the even kernel
  const nodes = Array.from({ length: steps + 1 }, (_, q) => {
    const z = q / steps
    const simpson = q === 0 || q === steps ? 1 : 2 + 2 * (q % 2)
    return ((2 * simpson * h) / 3) * Math.exp(beta * (Math.sqrt(1 - z * z) - 1))
  })
  return Float32Array.from({ length: n }, (_, i) => {
    const frequency = (2 * Math.PI * (i - (n >> 1)) * h) / m
    return 1 / nodes.reduce((sum, value, q) => sum + value * Math.cos(frequency * q), 0)
  })
}

/** The indices `0, ..., n - 1`. */
const range = (n: number): number[] => Array.from({ length: n }, (_, k) => k)

/** Offsets of the `width ** rank` grid points of a sample. */
const taps = (rank: number, width: number): number[][] => (rank ? taps(rank - 1, width).flatMap((tap) => range(width).map((o) => [...tap, o])) : [[]])

/** Linear position in the grid from the WGSL expressions of the positions along each dimension. */
const linear = (positions: string[]): string => positions.reduce((sum, p, k) => (k ? `(${sum}) * M[${5 + k}] + ${p}` : p), '')

/**
 * WGSL shared by both kernels. The weight of a sample at a grid point is `exp(beta * (sum - rank))` with the sum
 * of `semicircle` of their distances along each dimension. The meta buffer holds from `M[2]` on the number of
 * samples, of joint images and of grid points, and the size of the grid.
 */
const head = (width: number, bindings: string[]): string => `
fn semicircle(distance: f32) -> f32 {
  let z = ${2 / width} * distance;
  return sqrt(max(0.0, 1.0 - z * z));
}
${kernelHead(bindings.map((binding, k) => `@group(0) @binding(${k + 1}) var<storage, ${binding}>;`).join('\n'))}`

/** Kernel interpolating the oversampled grids at the samples: one thread per sample for all joint images. */
const interpolate = (rank: number, width: number, beta: number) => (): string => `
${head(width, ['read> G: array<vec2<f32>', 'read> P: array<f32', 'read> order: array<i32', 'read_write> O: array<vec2<f32>'])}
  var weight: array<array<f32, ${width}>, ${rank}>;
  var index: array<array<i32, ${width}>, ${rank}>;
  for (var k = 0; k < ${rank}; k++) {
    let u = P[i * ${rank} + k];
    let first = i32(ceil(u - ${width / 2}));
    for (var o = 0; o < ${width}; o++) {
      weight[k][o] = exp(${beta} * (semicircle(f32(first + o) - u) - 1.0));
      index[k][o] = (first + o + M[5 + k]) % M[5 + k];
    }
  }
  let batch = (i / M[2]) * M[3];
  for (var b = batch; b < batch + M[3]; b++) {
    var acc = vec2<f32>(0.0);
    ${taps(rank, width)
      .map((tap) => `acc += ${tap.map((o, k) => `weight[${k}][${o}]`).join(' * ')} * G[b * M[4] + ${linear(tap.map((o, k) => `index[${k}][${o}]`))}];`)
      .join('\n    ')}
    O[b * M[2] + order[i]] = acc;
  }
}`

/**
 * Kernel spreading the sorted samples to the oversampled grids: one thread per grid point and `CHUNK` joint images
 * sums the samples whose `width` grid points include it. `start` gives the first sample of each grid cell, by
 * which the samples are sorted, so these are contiguous along the last dimension. A thread per sample would
 * need to add floats atomically, which WebGPU cannot.
 */
const spread = (rank: number, width: number, beta: number) => (): string => {
  const last = rank - 1
  const outer = range(last)
  return `
fn distance(l: i32, u: f32, n: i32) -> f32 {
  let d = f32(l) - u;
  return d - f32(n) * round(d / f32(n));
}
${head(width, ['read> Y: array<vec2<f32>', 'read> P: array<f32', 'read> start: array<i32', 'read_write> O: array<vec2<f32>'])}
  let chunks = (M[3] + ${CHUNK - 1}) / ${CHUNK};
  let separate = i / M[4] / chunks;
  let joint = (i / M[4] % chunks) * ${CHUNK};
  let batch = separate * M[3] + joint;
  let count = min(${CHUNK}, M[3] - joint);
  var rest = i % M[4];
  ${range(rank)
    .reverse()
    .map((k) => `let l${k} = rest % M[${5 + k}]; rest /= M[${5 + k}];`)
    .join('\n  ')}
  let n = M[${5 + last}];
  let low = l${last} - ${width - 1};
  // the first grid points of the samples are low to l${last}, which wraps around in a second part
  var lower = array<i32, 2>(max(low, 0), low + n);
  var upper = array<i32, 2>(l${last} + 1, n);
  var acc: array<vec2<f32>, ${CHUNK}>;
  ${outer.map((k) => `for (var o${k} = 0; o${k} < ${width}; o${k}++) { let c${k} = (l${k} - o${k} + M[${5 + k}]) % M[${5 + k}];`).join('\n  ')}
    let row = separate * M[4] + ${linear([...outer.map((k) => `c${k}`), '0'])};
    for (var part = 0; part < 1 + i32(low < 0); part++) {
      for (var q = start[row + lower[part]]; q < start[row + upper[part]]; q++) {
        let sum = ${range(rank)
          .map((k) => `semicircle(distance(l${k}, P[q * ${rank} + ${k}], M[${5 + k}]))`)
          .join(' + ')};
        let weight = exp(${beta} * (sum - ${rank}.0));
        for (var c = 0; c < count; c++) { acc[c] += weight * Y[(batch - separate + c) * M[2] + q]; }
      }
    }
  ${'}'.repeat(last)}
  for (var c = 0; c < count; c++) { O[(batch + c) * M[4] + i % M[4]] = acc[c]; }
}`
}

/**
 * Non-uniform fast Fourier transform of fixed sample positions by gridding.
 *
 * The image is divided by the Fourier transform of a compact kernel, transformed on an oversampled grid and
 * interpolated at the samples with the kernel (type 2). Type 1 is the exact adjoint: the samples are spread to the
 * grid, transformed and divided by the same weights. The samples are sorted by their grid points, which keeps the
 * memory accesses of both kernels local.
 *
 * The kernel is the "exponential of semicircle" kernel of FINUFFT with a width chosen for an accuracy of `1e-6`.
 */
export class Nufft {
  /** Shape `(separate, rank, samples)` of the sample positions. */
  readonly shape: Shape
  /** Size of the image along the `rank` transformed dimensions. */
  readonly imSize: readonly number[]
  /** Size of the oversampled grid along the transformed dimensions. */
  readonly grid: number[]
  /** The transformed dimensions, which are the last `rank` ones. */
  private readonly dims: number[]
  /** Number of transformed dimensions, and width and shape parameter of the interpolation kernel. */
  private readonly kernel: [rank: number, width: number, beta: number]
  /**
   * Sorted sample positions on the grid, their original order, the first sample of each grid cell and the weights of
   * the deapodization.
   */
  private readonly buffers: { positions: Tensor; order: Tensor; start: Tensor; deapodization: Tensor }

  /**
   * @param omega - Sample positions in radians per pixel, i.e. `-pi` to `pi` over the field of view of the image, in C
   *   order of `shape`.
   * @param shape - `(separate, rank, samples)`: the number of separate trajectories, of transformed dimensions and of
   *   samples per trajectory.
   * @param imSize - Size of the image along the transformed dimensions.
   * @param oversampling - Ratio of the size of the oversampled grid to the size of the image; has to be larger than
   *   one.
   * @param scale - Factor that both transforms are multiplied by.
   */
  constructor(omega: Float64Array, shape: Shape, imSize: readonly number[], oversampling = 2.0, scale = 1) {
    const [nSeparate, rank, nSamples] = shape
    const [width, beta] = kernelParameters(oversampling)
    const grid = imSize.map((n) => gridSize(n, oversampling, width))
    this.shape = shape
    this.imSize = imSize
    this.grid = grid
    this.dims = imSize.map((_, k) => k - rank)
    this.kernel = [rank, width, beta]
    // positions on the grid with the zero frequency in the centre; the cell of a sample is its first grid point
    const unsorted = new Float32Array(nSeparate * nSamples * rank)
    const cell = new Int32Array(nSeparate * nSamples)
    for (let j = 0; j < cell.length; j++) {
      const separate = Math.floor(j / nSamples)
      cell[j] = separate
      for (let k = 0; k < rank; k++) {
        const u = (omega[(separate * rank + k) * nSamples + (j % nSamples)] / (2 * Math.PI) + 0.5) * grid[k]
        const wrapped = Math.fround(u - grid[k] * Math.floor(u / grid[k]))
        unsorted[j * rank + k] = wrapped
        cell[j] = cell[j] * grid[k] + ((Math.ceil(wrapped - width / 2) + grid[k]) % grid[k])
      }
    }
    const [order, start] = bucketOrder(cell, nSeparate * sizeOf(grid))
    const positions = new Float32Array(unsorted.length)
    order.forEach((j, q) => {
      for (let k = 0; k < rank; k++) positions[q * rank + k] = unsorted[j * rank + k]
    })
    const weight = (n: number, k: number): Tensor => tensor(deapodization(n, grid[k], width, beta), { shape: [n, ...imSize.slice(k + 1).map(() => 1)] })
    this.buffers = {
      positions: tensor(positions),
      order: tensor(
        order.map((j) => j % nSamples),
        { shape: [nSeparate, 1, nSamples] },
      ),
      start: tensor(start),
      deapodization: tidy(() => imSize.map(weight).reduce((a, b) => a.mul(b), tensor(scale))),
    }
  }

  /** Meta buffer of the kernels for images or samples of shape `(separate, joint, ...)`. The kernels do not read the last entry. */
  private meta([nSeparate, nJoint]: Shape): Int32Array {
    return Int32Array.of(0, 0, this.shape[2], nJoint, sizeOf(this.grid), ...this.grid, nSeparate)
  }

  /** `transform` of groups of joint images, whose oversampled grids together take at most 256 MB. */
  private grouped(x: Tensor, transform: (group: Tensor) => Tensor): Tensor {
    const size = Math.max(1, Math.floor(2 ** 25 / sizeOf(this.grid)))
    const groups = range(Math.ceil(x.shape[1] / size)).map((g) => x.narrow(1, g * size, Math.min(size, x.shape[1] - g * size)))
    return cat(groups.map((group) => tidy(() => transform(group))), 1)
  }

  /**
   * Evaluate the Fourier transform of images at the samples (type 2): `y_j = scale * sum_n x_n exp(-i omega_j . n)`
   * with `n` centred on the image.
   *
   * @param x - Images of shape `(separate, joint, *imSize)`.
   * @returns Complex samples of shape `(separate, joint, samples)`.
   */
  type2(x: Tensor): Tensor {
    const { positions, order, deapodization } = this.buffers
    return this.grouped(x, (images) => {
      const grid = padOrCrop(images.cast('complex64').mul(deapodization), this.grid, this.dims).fft(this.dims, 'backward', true)
      const out = Tensor.empty([...images.shape.slice(0, 2), this.shape[2]], 'complex64')
      run(
        `nufft:interpolate:${this.kernel}`,
        interpolate(...this.kernel),
        this.meta(images.shape),
        [...[grid, positions, order].map((t) => ({ buffer: t.storage.buffer })), { buffer: out.storage.buffer, write: true }],
        images.shape[0] * this.shape[2],
      )
      return out
    })
  }

  /**
   * Compute images from samples (type 1), the adjoint of `type2`: `x_n = scale * sum_j y_j exp(i omega_j . n)`.
   *
   * @param y - Samples of shape `(separate, joint, samples)`.
   * @returns Complex images of shape `(separate, joint, *imSize)`.
   */
  type1(y: Tensor): Tensor {
    const { positions, order, start, deapodization } = this.buffers
    return this.grouped(y, (samples) => {
      const sorted = samples.cast('complex64').takeAlongDim(order, -1)
      const grid = Tensor.empty([...samples.shape.slice(0, 2), ...this.grid], 'complex64')
      run(
        `nufft:spread:${this.kernel}`,
        spread(...this.kernel),
        this.meta(samples.shape),
        [...[sorted, positions, start].map((t) => ({ buffer: t.storage.buffer })), { buffer: grid.storage.buffer, write: true }],
        samples.shape[0] * Math.ceil(samples.shape[1] / CHUNK) * sizeOf(this.grid),
      )
      return padOrCrop(grid.ifft(this.dims, 'forward', true), this.imSize, this.dims).mul(deapodization)
    })
  }
}
