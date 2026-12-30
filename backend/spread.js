import { kernelHead, run } from "../kernels/backend/device.ts";
import { Tensor } from "../kernels/tensor/index.ts";

// One thread owns each output. The transpose uses the same kernel
// with its own CSR rows, so gridding requires no floating-point atomics.
export function spread(x, rows, columns, weights, outputShape, target) {
  const input = x.contiguous();
  const element = input.dtype === "complex64" ? "vec2<f32>" : "f32";
  const out = target ?? Tensor.empty(outputShape.toJs(), input.dtype);
  const nRows = rows.size - 1;
  const nCols = input.size / (out.size / nRows);
  run(
    `spread:${input.dtype}`,
    () => `${kernelHead(`
@group(0) @binding(1) var<storage, read> X: array<${element}>;
@group(0) @binding(2) var<storage, read> P: array<i32>;
@group(0) @binding(3) var<storage, read> C: array<i32>;
@group(0) @binding(4) var<storage, read> W: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<${element}>;`)}
  let row = i % M[2];
  let base = M[4] + (i / M[2]) * M[3];
  var sum = ${element}(0.0);
  for (var j = P[row]; j < P[row+1]; j++) {
    sum += X[base+C[j]] * W[j];
  }
  O[i] = sum;
}`,
    new Int32Array([0, 0, nRows, nCols, input.offset]),
    [
      { buffer: input.storage.buffer },
      { buffer: rows.storage.buffer },
      { buffer: columns.storage.buffer },
      { buffer: weights.storage.buffer },
      { buffer: out.storage.buffer, write: true },
    ],
    out.size,
  );
  return out;
}
