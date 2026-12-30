import { kernelHead, run } from "../kernels/backend/device.ts";
import { Tensor, tidy } from "../kernels/tensor/index.ts";

// Pyodide is little endian. Each pair holds the low word followed by the
// high word. Integer arithmetic wraps modulo 2^64, as in ATen.
const integer = `
fn minus(a: vec2u) -> vec2u {
  return vec2u(0u-a.x, ~a.y + u32(a.x == 0u));
}
// Reduce one word at a time without first truncating the signed index.
// The positive modulus is at most 2^31-1, so doubling a residue fits u32.
fn remainder64(a:vec2u,b:vec2u)->vec2u {
  let negative=(a.y>>31u)!=0u;
  let m=select(a,minus(a),negative);
  var r=m.y%b.x;
  if(r==0u){r=m.x%b.x;}
  else {
    for(var k=0u;k<32u;k++){
      r=((r<<1u)|((m.x>>(31u-k))&1u))%b.x;
    }
  }
  return vec2u(select(r,b.x-r,negative && r!=0u),0u);
}
fn product(a: vec2u, b: vec2u) -> vec2u {
  let lo = a.x & 65535u;
  let hi = a.x >> 16u;
  let l = b.x & 65535u;
  let h = b.x >> 16u;
  let mid = hi*l + ((lo*l) >> 16u);
  let carry = (mid >> 16u) + (((mid & 65535u) + lo*h) >> 16u);
  return vec2u(a.x*b.x, a.x*b.y + a.y*b.x + hi*h + carry);
}
fn key(a: vec2u) -> vec2u { return vec2u(a.x, a.y ^ 0x80000000u); }
`;

const relations = {
  eq: "same",
  ne: "!same",
  lt: "less",
  le: "less || same",
  gt: "greater",
  ge: "greater || same",
};
const arithmetic = {
  add: "vec2u(a.x+b.x,a.y+b.y+u32(a.x+b.x<a.x))",
  sub: "vec2u(a.x-b.x,a.y-b.y-u32(a.x<b.x))",
  mul: "product(a,b)",
  remainder: "remainder64(a,b)",
};

// Decode the float exponent so values beyond i32 retain their high word.
// Invalid and overflowing inputs follow the CPU conversion to INT64_MIN.
export function toLong(x) {
  const input = x.contiguous();
  const out = Tensor.empty([...input.shape, 2], "int32");
  run(
    "packed:toLong",
    () =>
      integer +
      kernelHead(`
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> O: array<vec2u>;`) +
      `
    let bits = X[i + M[2]];
    let exponent = i32((bits >> 23u) & 255u) - 127;
    let mantissa = (bits & 0x7fffffu) | 0x800000u;
    var words = vec2u(0);
    if (exponent >= 63) {
      words.y = 0x80000000u;
    } else if (exponent >= 55) {
      words.y = mantissa << u32(exponent - 55);
    } else if (exponent > 23) {
      words = vec2u(mantissa << u32(exponent - 23), mantissa >> u32(55 - exponent));
    } else if (exponent >= 0) {
      words.x = mantissa >> u32(23 - exponent);
    }
    O[i] = select(words, minus(words), (bits >> 31u) != 0u);
  }`,
    new Int32Array([0, 0, input.offset]),
    [
      { buffer: input.storage.buffer },
      { buffer: out.storage.buffer, write: true },
    ],
    input.size,
  );
  return out;
}

function shader(op, binary, scalar) {
  const predicate = op in relations;
  const header = kernelHead(`
@group(0) @binding(1) var<storage, read> X: array<vec2u>;
${binary && !scalar ? "@group(0) @binding(2) var<storage, read> Y: array<vec2u>;" : ""}
@group(0) @binding(${binary && !scalar ? 3 : 2}) var<storage, read_write> O: array<${predicate ? "u32" : "vec2u"}>;`);
  const start =
    integer +
    `
fn lt(a: vec2u,b: vec2u) -> bool {
  return a.y < b.y || (a.y == b.y && a.x < b.x);
}
` +
    header +
    `
  let first = M[2]+i*M[3];
  var a = X[first];`;
  if (op === "clamp")
    return (
      start +
      `
    let lo = vec2u(u32(M[6]), u32(M[7]));
    let hi = vec2u(u32(M[8]), u32(M[9]));
    a = select(a, lo, lt(key(a),key(lo)));
    O[i] = select(a, hi, lt(key(hi),key(a)));
  }`
    );
  if (op === "sum")
    return (
      start +
      `
    for (var j=1; j<M[3]; j++){
       let b = X[first+j];
       a = ${arithmetic.add};
    }
    O[i]=a;
  }`
    );
  if (op === "amin" || op === "amax")
    return (
      start +
      `
  for(var j=1; j<M[3]; j++){
    let b = X[first+j];
    if(${op === "amin" ? "lt(key(b),key(a))" : "lt(key(a),key(b))"}) { a=b; }
  }
  O[i]=a;
}`
    );
  if (!binary) {
    const expr =
      op === "abs" ? "select(a,minus(a),a.y >= 0x80000000u)" : "minus(a)";
    return start + `O[i]=${expr};}`;
  }
  const both =
    start +
    (scalar ? "let b=vec2u(u32(M[4]),u32(M[5]));" : "let b=Y[M[4]+i*M[5]];");
  if (!predicate) return both + `O[i]=${arithmetic[op]};}`;
  return (
    both +
    `
  let same=all(key(a)==key(b));
  let less=lt(key(a),key(b));
  let greater=lt(key(b),key(a));
  O[i]=u32(${relations[op]});
}`
  );
}

export function packed(x, y, op, shape, width, bounds = []) {
  return tidy(() => {
    const dims = Array.isArray(shape) ? shape : shape.toJs();
    const scalar = typeof y === "number";
    const target = [...dims, 2];
    const a = (
      width === 1 && (scalar || y) ? x.expand(target) : x
    ).contiguous();
    const b =
      !scalar && y && (y.size === 2 ? y : y.expand(target)).contiguous();
    const count = dims.reduce((s, n) => s * n, 1);
    const out =
      op in relations
        ? Tensor.empty(dims, "bool")
        : Tensor.empty([count * 2], "int32");
    const inputs = b ? [a, b] : [a];
    run(
      "packed:" + op + ":" + scalar,
      () => shader(op, scalar || !!b, scalar),
      new Int32Array([
        0,
        0,
        a.offset / 2,
        width,
        scalar ? y : b ? b.offset / 2 : 0,
        scalar ? Math.floor(y / 2 ** 32) : b?.size === 2 ? 0 : 1,
        ...bounds,
      ]),
      [
        ...inputs.map((t) => ({ buffer: t.storage.buffer })),
        { buffer: out.storage.buffer, write: true },
      ],
      count,
    );
    return out;
  });
}
