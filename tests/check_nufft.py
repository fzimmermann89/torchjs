"""Compare gridding against explicit Fourier sums and verify adjoint consistency."""

import torch, numpy as np
from pytorch_finufft import functional as nf

rng = np.random.default_rng(42)
for shape in [(13,), (15, 18), (6, 7, 8)]:
    p = rng.uniform(-np.pi, np.pi, (len(shape), 37)).astype("f")
    x = (rng.normal(size=(2, *shape)) + 1j * rng.normal(size=(2, *shape))).astype("F")
    y = (rng.normal(size=(2, 37)) + 1j * rng.normal(size=(2, 37))).astype("F")
    grid = np.indices(shape).reshape(len(shape), -1) - np.array(shape)[:, None] // 2
    exact = np.exp(-1j * p.T @ grid)
    points = torch.from_numpy(p)
    for factor in [2, 1.25]:
        forward = nf.finufft_type2(points, torch.from_numpy(x), upsampfac=factor)
        back = nf.finufft_type1(points, torch.from_numpy(y), shape, upsampfac=factor)
        for actual, expected in [
            (forward, x.reshape(2, -1) @ exact.T),
            (back, y @ exact.conj()),
        ]:
            err = np.linalg.norm(
                actual.numpy().reshape(expected.shape) - expected
            ) / np.linalg.norm(expected)
            print(shape, factor, float(err))
            assert err < 2e-5
assert nf._calls >= 12
p = torch.from_numpy(rng.uniform(-np.pi, np.pi, (2, 24576)).astype("f"))
generator = torch.Generator().manual_seed(42)
x = torch.randn(4, 192, 192, dtype=torch.complex64, generator=generator)
y = nf.finufft_type2(p, x)
z = nf.finufft_type1(p, y, (192, 192))
# Accumulate the reference inner products in double precision. The
# transforms under test still use complex64 for every sample.
x_ref, y_ref, z_ref = (t.numpy().astype(np.complex128) for t in (x, y, z))
np.testing.assert_allclose(np.vdot(x_ref, z_ref), np.vdot(y_ref, y_ref), rtol=2e-5)

from mr2.data.traj_calculators import KTrajectoryRadial2D
from mr2.operators import NonUniformFastFourierOp

traj = KTrajectoryRadial2D()(
    n_k0=24, k0_center=12, k1_idx=torch.arange(16).float()[:, None]
)
op = NonUniformFastFourierOp(("y", "x"), (24, 24), (24, 24), traj)
real = torch.randn(1, 2, 1, 24, 24, generator=generator)
(k,) = op(real)
assert k.dtype == torch.complex64
(normal,) = op.H(k)
(gram,) = op.gram(real)
relative = np.linalg.norm((normal - gram).numpy()) / np.linalg.norm(normal.numpy())
print("Toeplitz relative error", relative)
assert relative < 5e-5

from mr2.algorithms.dcf.dcf_pipe import dcf_pipe

p = torch.tensor(
    np.random.default_rng(42).uniform(-9, 9, (2, 180)), dtype=torch.float32
)
weights = dcf_pipe(p, (18, 18), n_iterations=4)
np.testing.assert_allclose(
    weights.numpy()[:6],
    [1.38950324, 0.91690034, 1.07496965, 1.21702635, 1.72663987, 1.95659983],
    rtol=2e-5,
)
np.testing.assert_allclose(weights.sum().item(), 215.58506775, rtol=1e-5)


def check_spread_only():
    from pytorch_finufft.spread import spread

    coords = np.random.default_rng(42).normal(size=(2, 45))
    for dtype in (np.complex64, np.complex128):
        for adjoint, count in ((True, 45), (False, 32 * 32)):
            x = np.arange(2 * count, dtype=dtype).reshape(2, count)
            real = spread(coords, x, (32, 32), adjoint)
            mixed = spread(coords, x * (1 + 1j), (32, 32), adjoint)
            assert real.dtype == dtype and not real.imag.any()
            np.testing.assert_allclose(real.real, mixed.real, rtol=1e-6)
            np.testing.assert_allclose(real.real, mixed.imag, rtol=1e-6)


check_spread_only()
