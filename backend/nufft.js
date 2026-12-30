import { step, cat } from "../kernels/tensor/index.ts";
import { Nufft } from "../kernels/nufft.ts";

// MR2 alternates between the image transform and a doubled Toeplitz grid.
// Keep both fixed geometries across iterations.
const plans = [];

function samePoints(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Only the trajectory and grid metadata live on the host. A resident tensor
// may be transformed repeatedly without mapping its sample or image buffers.
export function nufftPlan(coordinates, size, oversampling, separate = 1) {
  const view = coordinates.getBuffer("f64");
  try {
    const points = view.data;
    const key = [oversampling, separate, ...size].join(",");
    const hit = plans.findIndex(
      (entry) => entry.key === key && samePoints(points, entry.points),
    );
    if (hit >= 0) {
      const [entry] = plans.splice(hit, 1);
      plans.unshift(entry);
      return entry.plan;
    }
    const owned = points.slice();
    const shape = [
      separate,
      size.length,
      owned.length / (separate * size.length),
    ];
    const evicted = plans.length === 2 ? plans[1] : undefined;
    const plan = step(
      evicted?.plan,
      () => new Nufft(owned, shape, size, oversampling),
    );
    if (evicted) plans.pop();
    plans.unshift({ key, points: owned, plan });
    return plan;
  } finally {
    view.release();
  }
}

export function inverseReal(x, dims, length, norm) {
  // Hermitian symmetry is one-dimensional after inverting the other axes.
  const axes = Array.isArray(dims) ? dims.slice() : dims.toJs();
  const axis = axes.pop();
  const half = axes.length ? x.ifft(axes, norm) : x;
  const tail = length - half.shape.at(axis);
  const full = tail
    ? cat([half, half.narrow(axis, 1, tail).flip([axis]).conj()], axis)
    : half;
  return full.ifft([axis], norm).real().contiguous();
}
