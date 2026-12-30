import { kernelHead, run } from "../kernels/backend/device.ts";
import {
  stridedMeta,
  stridedPositions,
  META_INPUTS,
} from "../kernels/tensor/map.ts";

// These copies preserve the bit pattern, even for types WGSL cannot compute on.
// For narrow elements several threads may update different parts of one word.
export function copyBits(src, dst, bytes) {
  const count = dst.shape.reduce((a, b) => a * b, 1);
  const narrow = bytes < 4;
  const bits = bytes * 8;
  const perWord = 4 / bytes;
  const words = bytes / 4;
  run(
    "copyBits:" + bytes,
    () => `${kernelHead(`
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<${narrow ? "atomic<u32>" : "u32"}>;`)}
  ${stridedPositions(2, META_INPUTS)}
  ${
    narrow
      ? `
  let mask = (1u << ${bits}u) - 1u;
  let value = (X[u32(p0) / ${perWord}u] >> ((u32(p0) % ${perWord}u) * ${bits}u)) & mask;
  let offset = (u32(p1) % ${perWord}u) * ${bits}u;
  atomicAnd(&Y[u32(p1) / ${perWord}u], ~(mask << offset));
  atomicOr(&Y[u32(p1) / ${perWord}u], value << offset);`
      : `
  for(var j = 0u; j < ${words}u; j++) {
    Y[u32(p1) * ${words}u + j] = X[u32(p0) * ${words}u + j];
  }`
  }
}`,
    stridedMeta(dst.shape, [src, dst]),
    [
      { buffer: src.storage.buffer },
      { buffer: dst.storage.buffer, write: true },
    ],
    count,
  );
}
