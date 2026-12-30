"""Centered FFT and fixed-trajectory Fourier sums in native WebGPU storage."""

import native_kernels
import numpy as np
import torch
from mr2.operators import FastFourierOp
from pytorch_finufft.functional import finufft_type1, finufft_type2


def transfers():
    return native_kernels.stats.uploads, native_kernels.stats.readbacks


@torch.no_grad()
def check_fourier():
    torch.manual_seed(47)
    x = torch.randn(2, 7, 9, dtype=torch.complex64)
    op = FastFourierOp(dim=(-2, -1))
    points = torch.rand(2, 31) * (2 * torch.pi) - torch.pi
    data = x.cuda()
    before = transfers()
    k = op(data)[0]
    image = op.H(k)[0]
    samples = finufft_type2(points, data)
    adjoint = finufft_type1(points, samples, x.shape[-2:])
    assert transfers() == before

    trajectory = points.cuda()
    with_device_points = finufft_type2(trajectory, data)
    before = transfers()
    finufft_type1(trajectory, with_device_points, (7, 9))
    assert transfers() == before
    torch.testing.assert_close(with_device_points.cpu(), samples.cpu())
    trajectory[0].add_(0.25)
    shifted = points.clone()
    shifted[0] += 0.25
    torch.testing.assert_close(
        finufft_type2(trajectory, data).cpu(), finufft_type2(shifted, data).cpu()
    )

    # Alternating trajectories keep both geometries without another readback.
    first, second = points.cuda(), shifted.cuda()
    for p in (first, second):
        finufft_type2(p, data)
    before = transfers()
    for _ in range(2):
        for p in (first, second):
            finufft_type2(p.view(2, -1), data)
    assert transfers() == before
    for p, ref in ((first, points), (second, shifted)):
        torch.testing.assert_close(
            finufft_type2(p, data).cpu(), finufft_type2(ref, data).cpu()
        )

    expected = np.fft.fftshift(
        np.fft.fftn(
            np.fft.ifftshift(x.numpy(), axes=(-2, -1)), axes=(-2, -1), norm="ortho"
        ),
        axes=(-2, -1),
    )
    np.testing.assert_allclose(k.cpu().numpy(), expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(image.cpu(), x, rtol=2e-5, atol=2e-5)
    grid = np.indices((7, 9)).reshape(2, -1) - np.array([[3], [4]])
    matrix = np.exp(-1j * points.numpy().T @ grid)
    forward = x.numpy().reshape(2, -1) @ matrix.T
    normal = forward @ matrix.conj()
    np.testing.assert_allclose(samples.cpu().numpy(), forward, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(
        adjoint.cpu().numpy().reshape(2, -1), normal, rtol=2e-4, atol=2e-3
    )
    print("Native MR2 FFT and nonuniform Fourier sums passed")


check_fourier()


@torch.no_grad()
def check_nufft_batches():
    torch.manual_seed(298)
    # A non-leading trajectory axis, one input per trajectory, and two coils.
    coords = torch.rand(3, 2, 19) * (2 * torch.pi) - torch.pi
    x = torch.randn(3, 2, 7, 9, dtype=torch.complex64)
    data = x.cuda()
    single = x[0].cuda()
    before = transfers()
    batched = torch.vmap(finufft_type2, in_dims=(1, 0))(coords.movedim(0, 1), data)
    adjoint = torch.vmap(lambda p, y: finufft_type1(p, y, (7, 9)))(coords, batched)
    shared_data = torch.vmap(finufft_type2, in_dims=(0, None))(coords, single)
    shared_points = torch.vmap(finufft_type2, in_dims=(None, 0))(coords[0], data)
    direct = finufft_type2(coords[0], data)
    assert transfers() == before

    grid = np.indices((7, 9)).reshape(2, -1) - np.array([[3], [4]])
    matrices = np.exp(-1j * coords.numpy().transpose(0, 2, 1) @ grid)
    images = x.numpy().reshape(3, 2, -1)
    expected = images @ matrices.transpose(0, 2, 1)
    for result, ref in (
        (batched, expected),
        (adjoint, (expected @ matrices.conj()).reshape(x.shape)),
        (shared_data, images[0] @ matrices.transpose(0, 2, 1)),
        (shared_points, images @ matrices[0].T),
        (direct, images @ matrices[0].T),
    ):
        np.testing.assert_allclose(result.cpu().numpy(), ref, rtol=2e-4, atol=2e-3)
    print("Batched native NUFFT forward and adjoint passed")


check_nufft_batches()


def check_radial_operator():
    from mr2.data.traj_calculators import KTrajectoryRadial2D
    from mr2.operators import NonUniformFastFourierOp

    traj = KTrajectoryRadial2D()(
        n_k0=24, k0_center=12, k1_idx=torch.arange(16).float()[:, None]
    )
    op = NonUniformFastFourierOp(("y", "x"), (24, 24), (24, 24), traj)
    x = torch.randn(1, 2, 1, 24, 24, dtype=torch.complex64)
    data = x.cuda()
    with torch.no_grad():
        before = transfers()
        (samples,) = op(data)
        (image,) = op.H(samples)
        assert transfers() == before
    (expected,) = op(x)
    torch.testing.assert_close(samples.cpu(), expected, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(image.cpu(), op.H(expected)[0], rtol=2e-4, atol=2e-4)
    leaf = data.clone().requires_grad_()
    (grad,) = torch.autograd.grad(op(leaf)[0], leaf, samples)
    torch.testing.assert_close(grad.cpu(), image.cpu())
    print("Native MR2 radial operator passed")


check_radial_operator()


@torch.no_grad()
def check_spread():
    torch.manual_seed(81)
    for shape in ((5,), (11, 13), (4, 6, 8)):
        points = (torch.rand(len(shape), 47) - 0.5) * (4 * torch.pi)
        x = torch.randn(3, 2, *shape, dtype=torch.complex64)
        y = torch.randn(3, 2, 47, dtype=torch.complex64)
        data = x.cuda().transpose(0, 1)
        samples = y.cuda()[1:]
        reads = native_kernels.stats.readbacks
        forward = finufft_type2(points, data, gpu_spreadinterponly=1)
        adjoint = finufft_type1(points, samples, shape, gpu_spreadinterponly=1)
        assert native_kernels.stats.readbacks == reads
        expected = finufft_type2(points, x.transpose(0, 1), spreadinterponly=1)
        expected_adj = finufft_type1(points, y[1:], shape, spreadinterponly=1)
        torch.testing.assert_close(forward.cpu(), expected, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(adjoint.cpu(), expected_adj, rtol=2e-5, atol=2e-5)

    shape = (256, 256)
    points = ((torch.rand(2, 80 * 128) - 0.5) * (2 * torch.pi)).cuda()
    samples = torch.randn(80 * 128, dtype=torch.complex64).cuda()

    def pair():
        grid = finufft_type1(points, samples, shape, gpu_spreadinterponly=1)
        return finufft_type2(points, grid, gpu_spreadinterponly=1)

    pair()
    torch.cuda.synchronize()
    before = transfers()
    pair()
    torch.cuda.synchronize()
    assert transfers() == before
    print("Native Pipe gridding passed")


check_spread()


@torch.no_grad()
def check_inverse_real():
    for shape in ((2, 7), (3, 8), (2, 5, 9), (3, 4, 8)):
        dims = tuple(range(1, len(shape)))
        host = torch.randn(shape)
        for norm in ("backward", "ortho", "forward"):
            spectrum = torch.fft.rfftn(host, dim=dims, norm=norm).cuda()
            before = transfers()
            actual = torch.fft.irfftn(spectrum, s=shape[1:], dim=dims, norm=norm)
            assert transfers() == before
            torch.testing.assert_close(actual.cpu(), host, rtol=1e-4, atol=2e-5)
    print("Native inverse real FFT passed")


check_inverse_real()
