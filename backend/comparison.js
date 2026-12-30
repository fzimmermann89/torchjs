import { kernelHead, run } from "../kernels/backend/device.ts";
import {
  META_INPUTS,
  PRELUDE,
  Tensor,
  broadcastShapes,
  stridedMeta,
  stridedPositions,
} from "../kernels/tensor/index.ts";

// PyTorch uses |x - y| <= atol + rtol * |y|, with a separate exact
// equality check for matching infinities. Fuse the comparison into one pass.
export function isclose(x, y, rtol, atol, equalNaN) {
  const shape = broadcastShapes(x.shape, y.shape);
  const meta = stridedMeta(shape, [x, y], 3);
  const base = meta.length - 3;
  new Float32Array(meta.buffer).set([rtol, atol], base);
  meta[base + 2] = Number(equalNaN);
  const out = Tensor.empty(shape, "bool");
  run(
    "isclose:f32",
    () => `${PRELUDE}
${kernelHead(`
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<u32>;`)}
  ${stridedPositions(2, META_INPUTS)}
  let x = X[p0];
  let y = Y[p1];
  let rtol = bitcast<f32>(M[${base}]);
  let atol = bitcast<f32>(M[${base + 1}]);
  let error = abs(x - y);
  if (fnan(x) || fnan(y)) {
    O[i] = u32(M[${base + 2}] != 0 && fnan(x) && fnan(y));
  } else {
    O[i] = u32(x == y || (!nonfinite(error) && error <= atol + rtol * abs(y)));
  }
}`,
    meta,
    [
      { buffer: x.storage.buffer },
      { buffer: y.storage.buffer },
      { buffer: out.storage.buffer, write: true },
    ],
    out.size,
  );
  return out;
}
