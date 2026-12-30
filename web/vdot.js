// The inputs stay in Wasm memory. JS numbers accumulate in double precision,
// avoiding the large rounding error of the wheel's sequential float32 sum.
export function vdot(left, right, complex) {
  const x = left.getBuffer("f32");
  try {
    const y = right.getBuffer("f32");
    try {
      const a = x.data,
        b = y.data;
      let real = 0,
        imag = 0;
      if (complex) {
        for (let i = 0; i < a.length; i += 2) {
          real += a[i] * b[i] + a[i + 1] * b[i + 1];
          imag += a[i] * b[i + 1] - a[i + 1] * b[i];
        }
      } else {
        for (let i = 0; i < a.length; i++) real += a[i] * b[i];
      }
      return [real, imag];
    } finally {
      y.release();
    }
  } finally {
    x.release();
  }
}
