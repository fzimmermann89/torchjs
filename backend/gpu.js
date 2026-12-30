import { makeReadback, makeTransfer } from "./fft.js";
import { init } from "../kernels/backend/device.ts";
import { view } from "../kernels/backend/cpu/index.ts";
import { tensor, tidy } from "../kernels/tensor/index.ts";
import { nufftPlan } from "./nufft.js";
import { install } from "./native.js";

export async function connect(gpu) {
  const device = await init(gpu ? { backend: "gpu" } : { backend: "cpu" });
  const readback = device && makeReadback(device);
  const transfer = device && makeTransfer(device, readback);
  function execute(buffer, destination, shape, transform) {
    if (device) return transfer(buffer, destination, shape, transform);
    const input = buffer.getBuffer("f32");
    try {
      const data = input.data;
      const output = tidy(() =>
        transform(tensor(data, { shape, dtype: "complex64" })).contiguous(),
      );

      // With no pool threads the Wasm kernels complete inline, even without JSPI.
      try {
        const dest = destination.getBuffer("f32");
        try {
          const bytes = view(
            output.storage.buffer,
            output.offset * 8,
            output.size * 8,
          );
          dest.data.set(
            new Float32Array(bytes.buffer, bytes.byteOffset, output.size * 2),
          );
        } finally {
          dest.release();
        }
      } finally {
        output.dispose();
      }
    } finally {
      input.release();
    }
  }

  function nufft(
    buffer,
    destination,
    coordinates,
    imageSize,
    joint,
    adjoint,
    oversampling,
  ) {
    // The wider 1.25x spreading kernel loses precision on WebGPU.
    if (device) oversampling = 2;
    const size = imageSize.toJs();
    const plan = nufftPlan(coordinates, size, oversampling);
    const samples = plan.shape[2];
    return execute(
      buffer,
      destination,
      [1, joint, ...(adjoint ? [samples] : size)],
      (x) => (adjoint ? plan.type1(x) : plan.type2(x)),
    );
  }
  return {
    native: () => install(device),
    nufft,
  };
}
