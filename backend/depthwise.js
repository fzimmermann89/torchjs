import { kernelHead, run } from "../kernels/backend/device.ts";
import { Tensor } from "../kernels/tensor/tensor.ts";

// Use D,H,W coordinates in all three ranks. Omitted dimensions have size
// one and stride zero. Input and filter views keep their storage offsets.
const bindings = `
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
fn triple(b:i32) -> vec3i {
  return vec3i(M[b], M[b+1], M[b+2]);
}
fn volume(s:vec3i) -> i32 { return s.x * s.y * s.z; }
fn coordinates(i:i32, s:vec3i) -> vec3i {
  return vec3i((i / s.z / s.y) % s.x, (i / s.z) % s.y, i % s.z);
}
fn addr(b:i32, n:i32, c:i32, p:vec3i) -> i32 {
  return M[b] + n*M[b+1] + c*M[b+2] + p.x*M[b+3] + p.y*M[b+4] + p.z*M[b+5];
}`;

// Both forward and input gradient gather a single window per invocation.
// For the input gradient, invert the coordinate transform and skip points
// that fall between samples on a strided output grid.
function windowKernel(transpose) {
  return `${kernelHead(bindings)}
  let extent = triple(4);
  let taps = triple(7);
  let size = triple(10);
  let stepSize = triple(13);
  let padding = triple(16);
  let dilation = triple(19);
  let n = i / volume(size) / M[3];
  let c = (i / volume(size)) % M[3];
  let point = coordinates(i, size);
  var total = 0.0;
  for (var z=0; z<taps.x; z++) {
    for (var r=0; r<taps.y; r++) {
      for (var s=0; s<taps.z; s++) {
        let k = vec3i(z,r,s);
        ${
          transpose
            ? `
        let delta = point + padding - k*dilation;
        if (any(delta % stepSize != vec3i(0))) { continue; }
        let p = delta / stepSize;`
            : `
        let p = point * stepSize - padding + k*dilation;`
        }
        if (all(p >= vec3i(0)) && all(p < extent)) {
          total += X[addr(22,n,c,p)] * Y[addr(28,c,0,k)];
        }
      }
    }
  }
  O[i] = total;
}`;
}

// Weight gradients sum over the batch and every spatial position. Give
// each weight one workgroup so there is no cross-workgroup accumulation.
const lanes = 256;
function weightKernel() {
  return `
@group(0) @binding(0) var<storage, read> M: array<i32>;
${bindings}
var<workgroup> partials: array<f32, ${lanes}>;
@compute @workgroup_size(${lanes})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) tid: u32) {
  let i = i32(group.x) + i32(group.y) * (M[1] / ${lanes});
  let extent = triple(4);
  let size = triple(7);
  let taps = triple(10);
  let stepSize = triple(13);
  let origin = coordinates(i,taps) * triple(19) - triple(16);
  let c = i / volume(taps);
  var total = 0.0;
  if (c < M[3]) {
    for (var j=i32(tid); j<M[2]*volume(size); j+=${lanes}) {
      let n = j / volume(size);
      let q = coordinates(j, size);
      let p = q * stepSize + origin;
      if (all(p >= vec3i(0)) && all(p < extent)) {
        total += X[addr(22,n,c,p)] * Y[addr(28,n,c,q)];
      }
    }
  }
  partials[tid] = total;
  for (var gap=${lanes / 2}u; gap>0u; gap/=2u) {
    workgroupBarrier();
    if (tid < gap) { partials[tid] += partials[tid+gap]; }
  }
  if (tid == 0u && c < M[3]) { O[i] = partials[0]; }
}`;
}

export function depthwise(x, y, dims, name) {
  const rank = x.shape.length - 2;
  const [batch, channels] = x.shape;
  const triple = (a, v = 1) => [...Array(3 - rank).fill(v), ...a];
  const layout = (t) => [
    t.offset,
    t.strides[0],
    t.strides[1],
    ...triple(t.strides.slice(2), 0),
  ];
  const xs = x.shape.slice(2),
    ys = y.shape.slice(2);
  const size =
    name === "convolution"
      ? xs.map(
          (n, d) =>
            Math.floor(
              (n + 2 * dims[3 * d + 1] - dims[3 * d + 2] * (ys[d] - 1) - 1) /
                dims[3 * d],
            ) + 1,
        )
      : dims.slice(3 * rank);
  const weights = name === "convWeightGrad";
  const shape = weights ? [channels, 1, ...size] : [batch, channels, ...size];
  const out = Tensor.empty(shape, "float32");
  const field = (k) =>
    triple(
      xs.map((_, d) => dims[3 * d + k]),
      k === 1 ? 0 : 1,
    );
  const meta = new Int32Array([
    0,
    0,
    batch,
    channels,
    ...triple(xs),
    ...triple(ys),
    ...triple(size),
    ...field(0),
    ...field(1),
    ...field(2),
    ...layout(x),
    ...layout(y),
  ]);
  run(
    "depthwise:" + name,
    weights ? weightKernel : () => windowKernel(name === "convInputGrad"),
    meta,
    [
      { buffer: x.storage.buffer },
      { buffer: y.storage.buffer },
      { buffer: out.storage.buffer, write: true },
    ],
    out.size * (weights ? lanes : 1),
  );
  return out;
}
