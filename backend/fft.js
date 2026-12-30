import { copyToHost, flush } from "../kernels/backend/device.ts";
import { Tensor, tidy } from "../kernels/tensor/index.ts";

// Keep at most one staging buffer per worker. The buffer pool handles temporary
// device storage. PyTorch owns the inputs and outputs, even across JSPI calls.
export function makeTransfer(device, readback) {
  return async function transfer(source, destination, sizes, compute) {
    // A prior dispatch may still reference an allocation in the pool. Queue
    // that dispatch before writeBuffer overwrites the allocation.
    flush();
    const output = tidy(() => {
      const input = Tensor.empty(sizes, "complex64");
      const data = source.getBuffer("f32");
      try {
        device.queue.writeBuffer(input.storage.buffer, 0, data.data);
      } finally {
        data.release();
      }
      return compute(input).contiguous();
    });

    try {
      return readback(
        output.storage.buffer,
        8 * output.offset,
        8 * output.size,
        destination,
      );
    } finally {
      output.dispose();
    }
  };
}

export function makeReadback(device) {
  let spare, failure;
  // A rejected submission may leave old bytes in a reusable staging buffer.
  // Stop returning results until the worker is restarted.
  device.addEventListener("uncapturederror", (event) => {
    failure ??= new Error("WebGPU error: " + event.error.message);
  });
  device.lost.then((info) => {
    failure ??= new Error("WebGPU device lost: " + info.message);
  });
  return async function readback(buffer, offset, bytes, destination) {
    if (failure) throw failure;
    let stage = spare;
    spare = undefined;
    try {
      if (!stage || stage.size < bytes) {
        stage?.destroy();
        stage = device.createBuffer({
          size: bytes,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }
      copyToHost(buffer, offset, stage, bytes);
    } catch (error) {
      stage?.destroy();
      throw error;
    }

    // Borrowed proxies expire when we suspend. Reacquire the Wasm view after
    // mapAsync in case the memory grew, then copy directly to the CPU tensor.
    const dest = destination?.copy();
    try {
      await stage.mapAsync(GPUMapMode.READ, 0, bytes);
      if (failure) throw failure;
      // A scalar truth test can return a JS boolean without allocating a
      // Python output tensor or acquiring a Wasm buffer.
      const mapped = stage.getMappedRange(0, bytes);
      let value;
      if (dest) {
        const data = dest.getBuffer("u8");
        try {
          data.data.set(new Uint8Array(mapped));
        } finally {
          data.release();
        }
      } else {
        value = new Int32Array(mapped)[0] !== 0;
      }
      stage.unmap();
      if (!spare && stage.size <= 128 * 1024 * 1024) {
        spare = stage;
        stage = undefined;
      }
      return value;
    } finally {
      stage?.destroy();
      dest?.destroy();
    }
  };
}
