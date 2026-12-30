import { kernelHead, run } from "../kernels/backend/device.ts";
import { PRELUDE } from "../kernels/tensor/index.ts";

// Each invocation writes one destination element. For CHW the omitted
// batch dimension has zero stride. Index strides count 32-bit words.
function layout(tensor, index = false) {
  const strides = index ? tensor.strides.slice(0, -1) : tensor.strides;
  return [tensor.offset, ...(strides.length === 3 ? [0] : []), ...strides];
}

const forward = `
  let top = y * sy - py;
  let left = x * sx - px;
  let y0 = top + max(0, (dy-1-top) / dy) * dy;
  let x0 = left + max(0, (dx-1-left) / dx) * dx;
  var bits = 0xff800000u;
  var best = bitcast<f32>(bits);
  var pos = y0 * width + x0;
  for (var r = y0; r < min(height, top + ky * dy); r += dy) {
    for (var s = x0; s < min(width, left + kx * dx); s += dx) {
      let v = X[addr(15, n, c, r, s)];
      // PyTorch keeps the first maximum but the last NaN.
      if (v > best || fnan(v)) {
        best = v;
        pos = r * width + s;
      }
    }
  }
  Y[dst] = best;
  let j = addr(25, n, c, y, x);
  J[j] = pos;
  J[j+1] = 0;
`;

// Gather from the windows containing this pixel. Overlapping windows
// contribute independently without floating point atomics or scratch space.
const backward = `
  let y0 = (max(0, y + py - (ky-1) * dy) + sy-1) / sy;
  let x0 = (max(0, x + px - (kx-1) * dx) + sx-1) / sx;
  var total = 0.0;
  for (var r = y0; r <= min(height-1, (y+py)/sy); r++) {
    for (var s = x0; s <= min(width-1, (x+px)/sx); s++) {
      let j = addr(25, n, c, r, s);
      if (J[j] == y * M[12] + x && J[j+1] == 0) {
        total += X[addr(15, n, c, r, s)];
      }
    }
  }
  Y[dst] = total;
`;

export function maxPool(x, out, indices, options, isBackward) {
  const meta = new Int32Array([
    0,
    0,
    ...options,
    ...out.shape.slice(-3),
    ...x.shape.slice(-2),
    ...layout(x),
    ...layout(out),
    ...layout(indices, true),
  ]);
  run(
    isBackward ? "max_pool2d_backward" : "max_pool2d",
    () => `${PRELUDE}
${kernelHead(`
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, ${isBackward ? "read" : "read_write"}> J: array<i32>;
fn addr(b:i32, n:i32, c:i32, y:i32, x:i32) -> i32 {
  return M[b] + n*M[b+1] + c*M[b+2] + y*M[b+3] + x*M[b+4];
}`)}
  let ky=M[2]; let kx=M[3];
  let sy=M[4]; let sx=M[5];
  let py=M[6]; let px=M[7];
  let dy=M[8]; let dx=M[9];
  let height=M[13]; let width=M[14];
  let x=i%M[12]; let y=(i/M[12])%M[11];
  let plane=(i/M[12])/M[11];
  let n=plane/M[10]; let c=plane%M[10];
  let dst=addr(20,n,c,y,x);
  ${isBackward ? backward : forward}
}`,
    meta,
    [
      { buffer: x.storage.buffer },
      { buffer: out.storage.buffer, write: true },
      { buffer: indices.storage.buffer, write: !isBackward },
    ],
    out.size,
  );
}
