import { kernelHead, run } from "../kernels/backend/device.ts";
import { Tensor, filled } from "../kernels/tensor/index.ts";
import {
  META_INPUTS,
  stridedMeta,
  stridedPositions,
} from "../kernels/tensor/map.ts";

// Facts about the integers in a storage: checked bounds and mask counts.
// They hold for every alias until `forget` is called for a write.
const facts = new WeakMap();
export function forget(memory) {
  facts.delete(memory);
}
export function makeIndexFact(storage) {
  return (heap, address, size, kind, value) => {
    const p = address >>> 2;
    const rank = heap[p + 3];
    const memory = storage(heap[p]);
    const key = [
      size,
      kind,
      ...heap.subarray(p + 1, p + 4 + rank),
      ...heap.subarray(p + 20, p + 20 + rank),
    ].join();
    if (value < 0) return facts.get(memory)?.get(key) ?? -1;
    if (!facts.has(memory)) facts.set(memory, new Map());
    facts.get(memory).set(key, value);
    return value;
  };
}

// indexing.cpp passes raw bits: complex64 and int64 as two words, others as one.
const lanes = (x) => (x.dtype === "complex64" ? 2 : 1);
const cell = (width) => (width === 2 ? "vec2u" : "u32");
const bind = (slot, name, type, access = "read") =>
  `@group(0) @binding(${slot}) var<storage, ${access}> ${name}: array<${type}>;\n`;
const buffers = (inputs, output) => [
  ...inputs.map((t) => ({ buffer: t.storage.buffer })),
  { buffer: output.storage.buffer, write: true },
];
function parameters(shape, inputs, ...extra) {
  const meta = stridedMeta(shape, inputs, extra.length);
  meta.set(extra, meta.length - extra.length);
  return [meta, (k) => `M[${meta.length - extra.length + k}]`];
}
// The low and high words of a signed index.
const signed = (width) =>
  width === 2
    ? "let lo=X[p0].x; let hi=X[p0].y;"
    : "let lo=X[p0]; let hi=select(0u,0xffffffffu,(lo>>31u)!=0u);";

function bounds(x, _, flag, size, negative) {
  const width = lanes(x);
  const [meta, at] = parameters(x.shape, [x], size, negative, flag.offset);
  run(
    "indexBounds:" + width,
    () =>
      kernelHead(
        bind(1, "X", cell(width)) + bind(2, "O", "atomic<u32>", "read_write"),
      ) +
      `
  ${stridedPositions(1, META_INPUTS)}
  ${signed(width)}
  let size=u32(${at(0)});
  let back=${at(1)}!=0 && hi==0xffffffffu && lo!=0u && 0u-lo<=size;
  if (!back && (hi!=0u || lo>=size)) { atomicStore(&O[${at(2)}],1u); }
}`,
    meta,
    buffers([x], flag),
    x.size,
  );
}

// Add one wrapped coordinate, already checked, times the stride of its axis.
function offset(x, _, out, stride, size, [first]) {
  const width = lanes(x);
  const [meta, at] = parameters(x.shape, [x], stride, size, first);
  run(
    "indexOffset:" + width,
    () =>
      kernelHead(
        bind(1, "X", cell(width)) + bind(2, "O", "i32", "read_write"),
      ) +
      `
  ${stridedPositions(1, META_INPUTS)}
  ${signed(width)}
  let j=bitcast<i32>(lo)+select(0,${at(1)},hi!=0u);
  O[i]=select(O[i],0,${at(2)}!=0)+j*${at(0)};
}`,
    meta,
    buffers([x], out),
    x.size,
  );
}

function read(x, offsets, out) {
  const width = lanes(x);
  const [meta] = parameters(x.shape, [x, offsets]);
  run(
    "indexRead:" + width,
    () =>
      kernelHead(
        bind(1, "X", cell(width)) +
          bind(2, "J", "i32") +
          bind(3, "O", cell(width), "read_write"),
      ) +
      `
  ${stridedPositions(2, META_INPUTS)}
  O[i]=X[p0+J[p1]];
}`,
    meta,
    buffers([x, offsets], out),
    out.size,
  );
}

// Invocations have no order. First find the last writer of each element, then
// let only that one store its value, which also keeps two-word values intact.
function write(values, offsets, dst) {
  const width = lanes(dst);
  const last = filled([dst.storage.buffer.size / (4 * width)], 0, "int32");
  const [meta] = parameters(dst.shape, [offsets, dst]);
  run(
    "indexLast",
    () =>
      kernelHead(
        bind(1, "J", "i32") + bind(2, "W", "atomic<i32>", "read_write"),
      ) +
      `
  ${stridedPositions(2, META_INPUTS)}
  atomicMax(&W[p1+J[p0]],i+1);
}`,
    meta,
    buffers([offsets], last),
    dst.size,
  );
  run(
    "indexWrite:" + width,
    () =>
      kernelHead(
        bind(1, "X", cell(width)) +
          bind(2, "J", "i32") +
          bind(3, "W", "i32") +
          bind(4, "O", cell(width), "read_write"),
      ) +
      `
  ${stridedPositions(3, META_INPUTS)}
  let pos=p2+J[p1];
  if (W[pos]==i+1) { O[pos]=X[p0]; }
}`,
    parameters(dst.shape, [values, offsets, dst])[0],
    buffers([values, offsets, last], dst),
    dst.size,
  );
}

// kind: 0 float lanes, 1 int64 modulo 2^64, 2 int32.
function accumulate(values, offsets, dst, kind) {
  const width = lanes(dst);
  const float = (lane) => `
  { let value=bitcast<f32>(X[p0*${width}+${lane}]);
    var old=atomicLoad(&O[pos+${lane}]);
    loop {
      let sum=bitcast<u32>(bitcast<f32>(old)+value);
      let status=atomicCompareExchangeWeak(&O[pos+${lane}],old,sum);
      if (status.exchanged) { break; }
      old=status.old_value;
    } }`;
  const long = `
  let lo=X[p0*2];
  let old=atomicAdd(&O[pos],lo);
  atomicAdd(&O[pos+1],X[p0*2+1]+u32(old+lo<old));`;
  run(
    `indexAdd:${width}:${kind}`,
    () =>
      kernelHead(
        bind(1, "X", "u32") +
          bind(2, "J", "i32") +
          bind(3, "O", "atomic<u32>", "read_write"),
      ) +
      `
  ${stridedPositions(3, META_INPUTS)}
  let pos=(p2+J[p1])*${width};
  ${kind === 1 ? long : kind === 2 ? "atomicAdd(&O[pos],X[p0]);" : Array.from({ length: width }, (_, k) => float(k)).join("")}
}`,
    parameters(dst.shape, [values, offsets, dst])[0],
    buffers([values, offsets], dst),
    dst.size,
  );
}

// Exclusive prefix sum of n words, with the total in entry n. Sum blocks of
// 256, scan the block sums recursively, then expand each block from its base.
function prefix(x, n, out) {
  const blocks = Math.ceil(n / 256);
  let base = filled([1], 0, "int32");
  const block = "let first=i*256; let end=min(first+256,M[3]);";
  if (blocks > 1) {
    const sums = Tensor.empty([blocks], "int32");
    run(
      "indexBlockSum",
      () =>
        kernelHead(bind(1, "X", "i32") + bind(2, "O", "i32", "read_write")) +
        `
  ${block}
  var sum=0;
  for (var j=first; j<end; j++) { sum+=X[M[2]+j]; }
  O[i]=sum;
}`,
      new Int32Array([0, 0, x.offset, n]),
      buffers([x], sums),
      blocks,
    );
    base = Tensor.empty([blocks + 1], "int32");
    prefix(sums, blocks, base);
  }
  run(
    "indexBlockScan",
    () =>
      kernelHead(
        bind(1, "X", "i32") +
          bind(2, "B", "i32") +
          bind(3, "O", "i32", "read_write"),
      ) +
      `
  ${block}
  var sum=B[i];
  for (var j=first; j<end; j++) { O[j]=sum; sum+=X[M[2]+j]; }
  if (end==M[3]) { O[end]=sum; }
}`,
    new Int32Array([0, 0, x.offset, n]),
    buffers([x, base], out),
    blocks,
  );
}

// Decode the coordinates of the elements where the prefix sum increases.
function nonzero(positions, _, out, count, __, shape) {
  run(
    "indexNonzero",
    () =>
      kernelHead(bind(1, "P", "i32") + bind(2, "O", "vec2u", "read_write")) +
      `
  let row=P[i];
  if (P[i+1]==row) { return; }
  var rem=i;
  for (var d=M[2]-1; d>=0; d--) {
    O[row*M[2]+d]=vec2u(u32(rem%M[3+d]),0u);
    rem/=M[3+d];
  }
}`,
    new Int32Array([0, 0, shape.length, ...shape]),
    buffers([positions], out),
    count,
  );
}

// Called by dispatch as (x, y, dst, scalar, alpha, dims). All write to dst.
export const indexing = {
  indexBounds: bounds,
  indexOffset: offset,
  indexRead: read,
  indexWrite: write,
  indexAdd: accumulate,
  indexScan: (x, _, out) => prefix(x, x.size, out),
  indexNonzero: nonzero,
};
