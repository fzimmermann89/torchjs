import { Tensor, broadcastShapes } from "../kernels/tensor/index.ts";
import { kernelHead, run } from "../kernels/backend/device.ts";
import {
  stridedMeta,
  stridedPositions,
  META_INPUTS,
} from "../kernels/tensor/map.ts";

// Indexed by castKind in casts.cpp. Booleans have one u32 per element.
// A floating-point format is described by the number of stored fraction bits.
const formats = [
  { bits: 32, boolean: true },
  { bits: 8 },
  { bits: 8, signed: true },
  { bits: 16, signed: true },
  { bits: 32, signed: true },
  { bits: 64, signed: true },
  { bits: 16, frac: 10 },
  { bits: 16, frac: 7 },
  { bits: 32, frac: 23 },
  { bits: 64, frac: 52 },
  { bits: 32, frac: 23, complex: true },
  { bits: 64, frac: 52, complex: true },
];

// WGSL has neither i64 nor f64. Normalize a magnitude into two words with
// its leading bit at bit 63, so narrowing rounds only once. Reserve exponent
// 1024 for infinities and NaNs and use an all-zero magnitude for zero.
const numbers = `
struct NumberParts { mag:vec2u, exponent:i32, negative:bool }
fn negate64(v:vec2u)->vec2u {
  return vec2u(0u-v.x, ~v.y+u32(v.x==0u));
}
fn left(v:vec2u,n:u32)->vec2u {
  if(n==0u){return v;}
  if(n>=32u){return vec2u(0u,v.x<<(n-32u));}
  return vec2u(v.x<<n,(v.y<<n)|(v.x>>(32u-n)));
}
fn right(v:vec2u,n:u32)->vec2u {
  if(n==0u){return v;}
  if(n>=64u){return vec2u(0u);}
  if(n>=32u){return vec2u(v.y>>(n-32u),0u);}
  return vec2u((v.x>>n)|(v.y<<(32u-n)),v.y>>n);
}
fn normalizeBits(v:vec2u,exp:i32,negative:bool)->NumberParts {
  if(all(v==vec2u(0u))){return NumberParts(v,-2048,negative);}
  let n=select(countLeadingZeros(v.y),32u+countLeadingZeros(v.x),v.y==0u);
  return NumberParts(left(v,n),exp+63-i32(n),negative);
}
fn decodeInt(v:vec2u)->NumberParts {
  let negative = (v.y>>31u)!=0u;
  return normalizeBits(select(v,negate64(v),negative),0,negative);
}
fn decodeFloat(v:vec2u,bits:u32,frac:u32)->NumberParts {
  let bias=(1<<(bits-frac-2u))-1;
  let negative=right(v,bits-1u).x!=0u;
  let exp=i32(right(v,frac).x)&(bias*2+1);
  let unit=left(vec2u(1u,0u),frac);
  let fraction=v&(unit-vec2u(1u,u32(frac>=32u)));
  if(exp==bias*2+1){
    return NumberParts(vec2u(0u,select(0x80000000u,0xc0000000u,any(fraction!=vec2u(0u)))),1024,negative);
  }
  return normalizeBits(select(fraction,fraction|unit,exp!=0),max(1,exp)-bias-i32(frac),negative);
}
fn encodeInt(v:NumberParts,bits:u32,floating:bool)->vec2u {
  if(v.exponent<0){return vec2u(0u);}
  if(floating && v.exponent>=i32(max(32u,bits))-1){
    return select(vec2u(0x80000000u,0u),vec2u(0u,0x80000000u),bits==64u);
  }
  let mag=right(v.mag,u32(63-v.exponent));
  return select(mag,negate64(mag),v.negative);
}
fn roundEven(v:vec2u,n:u32)->vec2u {
  if(n>64u){return vec2u(0u);}
  let q=right(v,n);
  let halfBit=right(v,n-1u).x&1u;
  let trailing=any(left(v,65u-n)!=vec2u(0u));
  let plus=halfBit & ((q.x&1u)|u32(trailing));
  return vec2u(q.x+plus,q.y+u32(q.x+plus<q.x));
}
fn encodeFloat(v:NumberParts,bits:u32,frac:u32)->vec2u {
  let bias=(1<<(bits-frac-2u))-1;
  let sign=left(vec2u(u32(v.negative),0u),bits-1u);
  let exp=v.exponent+bias;
  if(exp>2*bias){
    let nan=v.exponent==1024 && v.mag.y==0xc0000000u;
    return sign|left(vec2u(u32(2*bias+1),0u),frac)|left(vec2u(u32(nan),0u),frac-1u);
  }
  let q=roundEven(v.mag,63u-frac+u32(max(0,1-exp)));
  // Adding the implicit bit advances the exponent, including a rounding carry.
  return sign|(q+left(vec2u(u32(max(0,exp-1)),0u),frac));
}
`;

function read(format, pos, array = "X") {
  const { bits, signed, frac } = format;
  let value;
  if (bits === 64)
    value = `vec2u(${array}[2u*(${pos})],${array}[2u*(${pos})+1u])`;
  else {
    let low = `${array}[${pos}]`;
    if (bits < 32)
      low = `extractBits(${array}[(${pos})/${32 / bits}u],((${pos})%${32 / bits}u)*${bits}u,${bits}u)`;
    if (signed)
      low = `bitcast<u32>(extractBits(bitcast<i32>(${low}),0u,${bits}u))`;
    value = `vec2u(${low},${signed ? `0u-(${low}>>31u)` : "0u"})`;
  }
  return frac
    ? `decodeFloat(${value},${bits}u,${frac}u)`
    : `decodeInt(${value})`;
}

function shader(src, dst, neg, conj) {
  const { bits, frac } = dst;
  const narrow = bits < 32;
  let body = `var re=${read(src, src.complex ? "2u*u32(p0)" : "u32(p0)")};
    var im=${src.complex ? read(src, "2u*u32(p0)+1u") : "NumberParts(vec2u(0u),-2048,false)"};`;
  if (neg) body += "re.negative=!re.negative;";
  if (!!neg !== !!conj) body += "im.negative=!im.negative;";
  if (dst.boolean) body += "Y[p1]=u32(any((re.mag|im.mag)!=vec2u(0u)));";
  else
    for (const component of dst.complex ? ["re", "im"] : ["re"]) {
      const value = frac
        ? `encodeFloat(${component},${bits}u,${frac}u)`
        : `encodeInt(${component},${bits}u,${!!src.frac})`;
      const pos = dst.complex
        ? `(2u*u32(p1)+${component === "im" ? 1 : 0}u)`
        : "u32(p1)";
      body += `let out_${component}=${value};`;
      if (narrow)
        body += `
      let slot=${pos}/${32 / bits}u;
      let offset=(${pos}%${32 / bits}u)*${bits}u;
      let mask=${2 ** bits - 1}u;
      atomicAnd(&Y[slot],~(mask<<offset));
      atomicOr(&Y[slot],(out_re.x&mask)<<offset);`;
      else if (bits === 64)
        body += `Y[2u*${pos}]=out_${component}.x;Y[2u*${pos}+1u]=out_${component}.y;`;
      else body += `Y[${pos}]=out_${component}.x;`;
    }
  return (
    numbers +
    kernelHead(`
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<${narrow ? "atomic<u32>" : "u32"}>;`) +
    stridedPositions(2, META_INPUTS) +
    body +
    "}"
  );
}

export function castInto(src, dst, from, to, [neg, conj]) {
  run(
    `cast:${from}:${to}:${neg}:${conj}`,
    () => shader(formats[from], formats[to], neg, conj),
    stridedMeta(dst.shape, [src, dst]),
    [
      { buffer: src.storage.buffer },
      { buffer: dst.storage.buffer, write: true },
    ],
    dst.shape.reduce((a, b) => a * b, 1),
  );
}

// Subtract aligned mantissas before rounding the error to f32. Converting
// operands first would conflate adjacent long integers and close doubles.
// Use the same power-of-two scale for the error and the tolerance.
const compareParts = `
fn nanPart(a:NumberParts)->bool {
  return a.exponent==1024 && a.mag.y==0xc0000000u;
}
fn samePart(a:NumberParts,b:NumberParts)->bool {
  return a.exponent==b.exponent && all(a.mag==b.mag) && (a.negative==b.negative || a.exponent == -2048);
}
fn scaled(a:NumberParts,e:i32)->f32 {
  return f32(a.mag.y)*exp2(f32(a.exponent-e-31));
}
fn difference(a:NumberParts,b:NumberParts,e:i32)->f32 {
  if(a.negative!=b.negative){return scaled(a,e)+scaled(b,e);}
  let m=max(a.exponent,b.exponent);
  let u=right(a.mag,u32(m-a.exponent));
  let v=right(b.mag,u32(m-b.exponent));
  let swap=u.y<v.y || (u.y==v.y && u.x<v.x);
  let hi=select(u,v,swap);
  let lo=select(v,u,swap);
  let d=hi-lo-vec2u(0u,u32(hi.x<lo.x));
  return scaled(normalizeBits(d,m-63,false),e);
}
`;

export function compareStorage(
  x,
  y,
  rtol,
  atol,
  [kind, equalNaN, negX, negY, conjX, conjY],
) {
  const shape = broadcastShapes(x.shape, y.shape);
  const out = Tensor.empty(shape, "bool");
  const meta = stridedMeta(shape, [x, y], 2);
  const base = meta.length - 2;
  new Float32Array(meta.buffer).set([rtol, atol], base);
  const format = formats[kind];
  const readPart = (array, pos, imag, neg, conj) => {
    if (imag && !format.complex) return "NumberParts(vec2u(0u),-2048,false)";
    const index = format.complex
      ? `2u*u32(${pos})+${Number(imag)}u`
      : `u32(${pos})`;
    const expr = read(format, index, array);
    return neg !== (imag ? conj : 0) ? `invert(${expr})` : expr;
  };
  run(
    "compare:" + [kind, equalNaN, negX, negY, conjX, conjY].join(":"),
    () =>
      numbers +
      compareParts +
      kernelHead(`
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read> Y: array<u32>;
@group(0) @binding(3) var<storage, read_write> O: array<u32>;
fn invert(a:NumberParts)->NumberParts {return NumberParts(a.mag,a.exponent,!a.negative);}
`) +
      stridedPositions(2, META_INPUTS) +
      `
 let a=${readPart("X", "p0", false, negX, conjX)};
 let b=${readPart("Y", "p1", false, negY, conjY)};
 let c=${readPart("X", "p0", true, negX, conjX)};
 let d=${readPart("Y", "p1", true, negY, conjY)};
 let nanX=nanPart(a)||nanPart(c);
 let nanY=nanPart(b)||nanPart(d);
 let e=max(max(a.exponent,b.exponent),max(c.exponent,d.exponent));
 if(nanX || nanY){O[i]=u32(${!!equalNaN} && nanX && nanY);}
 else if(samePart(a,b)&&samePart(c,d)){O[i]=1u;}
 else if(e==1024 || (M[${base}]==0 && M[${base + 1}]==0)){O[i]=0u;}
 else {
   let diff=length(vec2f(difference(a,b,e),difference(c,d,e)));
   let scale=length(vec2f(scaled(b,e),scaled(d,e)));
   let absTol=bitcast<f32>(M[${base + 1}]);
   let bound=select(0.0,ldexp(absTol,clamp(-e,-280,128)),absTol>0.0);
   O[i]=u32(diff<=bound+bitcast<f32>(M[${base}])*scale);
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
