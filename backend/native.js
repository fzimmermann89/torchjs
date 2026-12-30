import { depthwise } from "./depthwise.js";
import { maxPool } from "./pooling.js";
import { castInto, compareStorage } from "./casts.js";
import { copyBits } from "./copy.js";
import { convTranspose, kernelCotangent } from "../kernels/tensor/conv.ts";
import { indexing, makeIndexFact, forget } from "./indexing.js";
import { acquire, flush, copyToHost } from "../kernels/backend/device.ts";
import { makeReadback } from "./fft.js";
import {
  padNd,
  adjointPadNd,
  resizeMatrix,
  complex,
  angle,
  matmul,
  noGrad,
  norm,
  clamp,
  relu,
  pow,
  where,
  polar,
  complexFrom,
  remainder,
  logicalNot,
  logicalAnd,
  logicalOr,
  broadcastShapes,
  round,
  floor,
  ceil,
  sqrt,
  exp,
  log,
  sin,
  cos,
  reciprocal,
  sgn,
  mean,
  max,
  min,
  lt,
  ge,
  gt,
  eq,
  ne,
  all,
  any,
  isFinite,
  abs,
  tidy,
  copy,
  filled,
  assign,
  add,
  sub,
  mul,
  div,
  neg,
  maximum,
  conv,
  le,
  vdot,
  sum,
  conj,
} from "../kernels/tensor/index.ts";
import { Tensor, Storage } from "../kernels/tensor/tensor.ts";
import { packed, toLong } from "./packed.js";
import { isclose } from "./comparison.js";
import { spread } from "./spread.js";
import { nufftPlan, inverseReal } from "./nufft.js";

// One retained storage per C++ DataPtr. Views share the same DataPtr, so
// Python never needs a JS tensor proxy or finalizer just to change strides.
const allocations = new Map();
let next = 1;
const stats = { allocations: 0, dispatches: 0, uploads: 0, readbacks: 0 };
function retain(storage) {
  stats.allocations++;
  const id = next++;
  if (id > 0x7fffffff) throw Error("WebGPU handle space exhausted");
  allocations.set(id, storage.retain());
  return id;
}
function storage(id) {
  const value = allocations.get(id);
  if (!value) throw Error("Unknown WebGPU storage " + id);
  return value;
}

// One previous comparison per input storage. A result keeps its own observation
// even if a later write invalidates the source, as required for eager tensors.
const comparisons = new WeakMap();
const predicates = new WeakMap();
const relations = new Set(["eq", "ne", "ge", "gt", "le", "lt"]);

function invalidate(memory) {
  forget(memory);
  comparisons.delete(memory);
  predicates.delete(memory);
}

export function install(device) {
  const read = makeReadback(device);
  globalThis.torchGPU = {
    indexFact: makeIndexFact(storage),
    dispatch,
    copyStorage(dst, src, bytes) {
      copyToHost(
        storage(src).buffer,
        0,
        storage(dst).buffer,
        Math.ceil(bytes / 4) * 4,
      );
    },
    allocate(bytes) {
      return retain(new Storage(acquire(bytes)));
    },
    release(id) {
      storage(id).free();
      allocations.delete(id);
    },
    upload(id, offset, data) {
      invalidate(storage(id));
      stats.uploads++;
      flush();
      if (data.byteLength % 4) {
        const padded = new Uint8Array(Math.ceil(data.byteLength / 4) * 4);
        padded.set(data);
        data = padded;
      }
      device.queue.writeBuffer(storage(id).buffer, offset, data);
    },
  };
  return {
    spread(
      input,
      offset,
      length,
      output,
      shape,
      rowId,
      nRows,
      colId,
      nTaps,
      weightId,
    ) {
      stats.dispatches++;
      invalidate(storage(output));
      tidy(() => {
        const x = new Tensor(
          storage(input),
          [length],
          "complex64",
          [1],
          offset,
        );
        const rows = new Tensor(storage(rowId), [nRows], "int32");
        const columns = new Tensor(storage(colId), [nTaps], "int32");
        const weights = new Tensor(storage(weightId), [nTaps], "float32");
        const out = new Tensor(storage(output), shape.toJs(), "complex64");
        spread(x, rows, columns, weights, shape, out);
      });
    },
    nufft,
    stats,
    live: () => allocations.size,
    synchronize() {
      flush();
      return device.queue.onSubmittedWorkDone();
    },
    readBool(id, offset) {
      const memory = storage(id);
      let observation = offset === 0 && predicates.get(memory);
      if (offset === 0 && !observation) {
        observation = {};
        predicates.set(memory, observation);
      }
      if (observation && observation.value !== undefined)
        return observation.value;
      stats.readbacks++;
      return read(memory.buffer, offset * 4, 4).then((value) => {
        if (observation) observation.value = value;
        return value;
      });
    },
    download(id, offset, bytes, destination) {
      stats.readbacks++;
      return read(storage(id).buffer, offset, bytes, destination);
    },
  };
}
const unary = {
  angle,
  relu,
  neg,
  bitwise_not: logicalNot,
  abs,
  isfinite: isFinite,
  isnan: (x) => x.isNaN(),
  round,
  floor,
  ceil,
  sqrt,
  exp,
  log,
  sin,
  cos,
  reciprocal,
  sgn,
};
const reductions = { all, any, sum, mean, amax: max, amin: min };
const binary = {
  mm: matmul,
  bmm: matmul,
  pow,
  polar,
  complex: complexFrom,
  add,
  sub,
  mul,
  div,
  le,
  lt,
  ge,
  gt,
  eq,
  ne,
  remainder,
  bitwise_and: logicalAnd,
  bitwise_or: logicalOr,
  maximum,
  clamp_min: maximum,
  vdot,
};

const dispatch = (
  name,
  heap,
  first,
  second,
  destination,
  scalar,
  alpha,
  dims,
) => {
  stats.dispatches++;
  const borrowed = new Set();
  function wrap(address) {
    const p = address >>> 2;
    const id = heap[p],
      rank = heap[p + 3];
    const memory = storage(id);
    borrowed.add(memory);
    // See Layout in aten.cpp. Shape and strides each reserve 16 words.
    const vector = (i) => Array.from(heap.subarray(i, i + rank));
    if (name === "copyBits" || name === "castInto" || name === "compareStorage")
      return {
        storage: memory,
        rank,
        shape: vector(p + 4),
        strides: vector(p + 20),
        offset: heap[p + 2],
      };
    if (heap[p + 1] & 16) {
      return new Tensor(
        memory,
        [...vector(p + 4), 2],
        "int32",
        [...vector(p + 20).map((s) => s * 2), 1],
        heap[p + 2] * 2,
      );
    }
    let tensor = new Tensor(
      memory,
      vector(p + 4),
      heap[p + 1] & 8 ? "bool" : heap[p + 1] & 1 ? "complex64" : "float32",
      vector(p + 20),
      heap[p + 2],
    );
    if (heap[p + 1] & 2) tensor = conj(tensor);
    if (heap[p + 1] & 4) tensor = neg(tensor);
    return tensor;
  }
  let observation;
  function compute() {
    const x = wrap(first),
      dst = destination ? wrap(destination) : null;
    if (dst && name !== "where") invalidate(dst.storage);
    if (name === "castInto") {
      castInto(x, dst, scalar, alpha, dims);
      return null;
    }
    if (name === "copyBits") {
      copyBits(x, dst, scalar);
      return null;
    }
    if (!dst && x.size === 1) {
      if (!second && x.dtype === "float32" && relations.has(name)) {
        observation = comparisons.get(x.storage);
        if (
          !observation ||
          observation.name !== name ||
          observation.offset !== x.offset ||
          !Object.is(observation.scalar, scalar)
        ) {
          observation = { name, offset: x.offset, scalar };
          comparisons.set(x.storage, observation);
        }
      } else if (
        x.offset === 0 &&
        x.dtype === "bool" &&
        (name === "all" || name === "any")
      ) {
        observation = predicates.get(x.storage);
      }
    }
    let y = second ? wrap(second) : scalar;
    let result;
    if (name === "maxPool") {
      if (!scalar) invalidate(y.storage);
      maxPool(x, dst, y, dims, !!scalar);
      return null;
    }
    if (Object.hasOwn(indexing, name)) {
      indexing[name](x, y, dst, scalar, alpha, dims);
      return null;
    }
    if (name === "compareStorage")
      return compareStorage(x, y, scalar, alpha, dims);
    if (name === "replicate") {
      const widths = [];
      for (let i = dims.length - 2; i >= 0; i -= 2)
        widths.push([dims[i], dims[i + 1]]);
      return (scalar ? adjointPadNd : padNd)(x, widths, { mode: "replicate" });
    }
    if (name === "linearResize" || name === "nearestResize") {
      const mode = name === "linearResize" ? "linear" : "nearest";
      let output = x;
      for (let j = 0; j < dims.length; j++) {
        const i = scalar ? dims.length - 1 - j : j;
        const n = x.shape[i + 2],
          size = dims[i];
        if (n === size) continue;
        const matrix = scalar
          ? resizeMatrix(mode, size, n, !!alpha).H
          : resizeMatrix(mode, n, size, !!alpha);
        output = matrix.matvec(output, i + 2);
      }
      return output;
    }
    if (name === "argmax" || name === "argmin")
      return toLong(x[name](scalar, !!alpha).cast("float32"));
    if (name.startsWith("complex_"))
      return binary[name.slice(8)](x, complex(scalar, alpha));
    if (name === "clamp")
      return x.dtype === "int32"
        ? packed(x, null, name, x.shape.slice(0, -1), 1, dims)
        : clamp(x, scalar, alpha);
    if (name === "isclose") {
      if (!second)
        y = filled(
          [],
          new Float32Array(new Int32Array([dims[1]]).buffer)[0],
          "float32",
        );
      return isclose(x, y, scalar, alpha, !!dims[0]);
    }
    if (name === "linalg_vector_norm")
      return norm(x, dims.length ? dims : undefined, !!alpha);
    if (name === "where") return where(x, y, dst);
    if (name === "fill") {
      assign(dst, scalar);
      return null;
    }
    if (name === "clone" && dst) {
      assign(dst, x);
      return null;
    }
    if (name === "roundDecimals") {
      const scale = 10 ** Math.abs(scalar);
      result =
        scalar >= 0
          ? div(round(mul(x, scale)), scale)
          : mul(round(div(x, scale)), scale);
    } else if (name === "lerp") result = add(x, mul(sub(y, x), scalar));
    else if (name === "_fft_c2r")
      result = inverseReal(
        x,
        dims,
        alpha,
        ["forward", "ortho", "backward"][scalar],
      );
    else if (name === "roll") {
      const shifted =
        dims.length === 1
          ? x.reshape([-1]).roll(dims[0], 0).reshape(x.shape)
          : x.roll(
              dims.filter((_, i) => i % 2 === 1),
              dims.filter((_, i) => i % 2 === 0),
            );
      result = shifted.storage === x.storage ? copy(shifted) : shifted;
    } else if (
      x.dtype === "int32" &&
      (name === "amax" || name === "amin" || name === "sum")
    ) {
      const shape = x.shape.slice(0, -1);
      const axes = dims.length ? dims : shape.map((_, i) => i);
      const kept = shape.map((_, i) => i).filter((i) => !axes.includes(i));
      const data = x.permute([...kept, ...axes, shape.length]);
      const width = axes.reduce((v, axis) => v * shape[axis], 1);
      if (!width) throw new Error("Cannot reduce an empty dimension");
      result = packed(
        data,
        null,
        name,
        kept.map((i) => shape[i]),
        width,
      );
    } else if (x.dtype === "int32" && name !== "clone") {
      const shape = x.shape.slice(0, -1);
      const dims = second
        ? broadcastShapes(shape, y.shape.slice(0, -1))
        : shape;
      result = packed(x, y, name, dims, 1);
      if (dst) result = result.reshape(dst.shape);
    } else if (name === "_fft_c2c") {
      const norm = ["backward", "ortho", "forward"][
        alpha ? scalar : 2 - scalar
      ];
      result = alpha ? x.fft(dims, norm) : x.ifft(dims, norm);
    } else if (reductions[name])
      result = reductions[name](x, dims.length ? dims : undefined, !!alpha);
    else if (name === "_conj_physical") result = conj(x);
    else if (name === "clone") result = copy(x);
    else if (
      ["convolution", "convInputGrad", "convWeightGrad"].includes(name)
    ) {
      if (scalar) return depthwise(x, y, dims, name);
      const rank = x.shape.length - 2;
      const axisParams = (field) =>
        dims.slice(0, 3 * rank).filter((_, i) => i % 3 === field);
      const options = {
        channelDim: 1,
        stride: axisParams(0),
        padding: axisParams(1),
        dilation: axisParams(2),
      };
      const size = dims.slice(3 * rank);
      if (name === "convolution") result = conv(x, y, options);
      else if (name === "convInputGrad")
        result = convTranspose(x, y, { ...options, outputSize: size });
      else
        result = kernelCotangent(x, y, {
          ...options,
          size,
          dims: size.map((_, i) => i + 2),
          padding: options.padding.map((p) => [p, p]),
        }).contiguous();
    } else if (name === "conv1d")
      result = conv(x, y, {
        channelDim: 1,
        padding: [
          [Math.floor((y.shape[2] - 1) / 2), Math.floor(y.shape[2] / 2)],
        ],
      });
    else if (unary[name]) result = unary[name](x);
    else {
      if (alpha !== 1) y = mul(y, alpha);
      result = binary[name](x, y);
    }
    if (dst) {
      assign(dst, result);
      return null;
    }
    if (borrowed.has(result.storage) || result.offset || !result.isContiguous)
      return copy(result);
    return result;
  }
  // ATen owns the autograd graph, including for operations run with gradients enabled.
  const output = noGrad(() => tidy(compute));
  if (!output) return 1;
  if (observation) predicates.set(output.storage, observation);
  const id = retain(output.storage);
  output.dispose();
  return id;
};

// FINUFFT provides the trajectory as CPU doubles. The samples and output stay
// in PyTorch buffers on the same GPUDevice as the FFT kernels.
function nufft(input, output, shape, coordinates, size, adjoint, separate) {
  stats.dispatches++;
  const dims = size.toJs();
  const plan = nufftPlan(coordinates, dims, 2, separate);
  tidy(() => {
    const x = new Tensor(storage(input), shape.toJs(), "complex64");
    const batch = x.shape.slice(0, adjoint ? -1 : -dims.length);
    const data = x.reshape([
      separate,
      -1,
      ...(adjoint ? [plan.shape[2]] : dims),
    ]);
    const result = adjoint ? plan.type1(data) : plan.type2(data);
    invalidate(storage(output));
    const target = new Tensor(
      storage(output),
      [...batch, ...(adjoint ? dims : [plan.shape[2]])],
      "complex64",
    );
    assign(target, result.reshape(target.shape));
  });
}
