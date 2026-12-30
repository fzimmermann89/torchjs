"""Run in the experimental native WebGPU worker."""

import gc
import native_kernels
import torch
from mr2.operators import FiniteDifferenceOp

torch.manual_seed(9)
host = torch.randn(16, 24, dtype=torch.complex64)
x = host.cuda()
assert type(x) is torch.Tensor and x.device == torch.device("webgpu:0")
assert torch.empty((4, 4), dtype=x.dtype, device="cuda").device == x.device
assert host.to("cuda").device == x.device
before_views = native_kernels.stats.to_py()
view = x[1:, 2::2].T
assert view.untyped_storage()._cdata == x.untyped_storage()._cdata
assert native_kernels.stats.to_py() == before_views
assert torch.ops.webgpu.buffer_id(view) == torch.ops.webgpu.buffer_id(x)
assert view.storage_offset() == 26 and view.stride() == (2, 24)
torch.testing.assert_close(view.cpu(), host[1:, 2::2].T)
torch.testing.assert_close((x.conj() * x).cpu(), host.conj() * host)

for fn in (torch.view_as_real, lambda a: a * a, torch.fft.fftn):

    def forward_backward(a):
        leaf = a.detach().requires_grad_()
        out = fn(leaf)
        grad = torch.ones(out.shape, dtype=out.dtype).to(out.device)
        return torch.autograd.grad(out, leaf, grad)[0].cpu()

    torch.testing.assert_close(
        forward_backward(x), forward_backward(host), atol=1e-4, rtol=1e-4
    )

op = FiniteDifferenceOp(dim=(-2, -1), mode="forward")
with torch.no_grad():
    torch.testing.assert_close(op(x)[0].cpu(), op(host)[0])
    torch.testing.assert_close(op.gram(x)[0].cpu(), op.gram(host)[0])
    alias = (x + x).T
    gc.collect()
    torch.testing.assert_close(alias.cpu(), (host + host).T)
    before = native_kernels.live()
    for _ in range(32):
        (x * x).sum(0)
    gc.collect()
    assert native_kernels.live() == before
print("Native WebGPU views, gradients, FFT, finite differences and storage passed")
from pytorch_finufft.functional import finufft_type1, finufft_type2

points = torch.rand(2, 45) * 6 - 3
samples = finufft_type2(points, x)
assert type(samples) is torch.Tensor and samples.device == x.device
expected = finufft_type2(points, host)
torch.testing.assert_close(samples.cpu(), expected, rtol=2e-5, atol=2e-5)
image = finufft_type1(points, samples, host.shape)
torch.testing.assert_close(
    image.cpu(), finufft_type1(points, expected, host.shape), rtol=2e-5, atol=2e-4
)
print("Native WebGPU NUFFT and adjoint passed")

v = x.detach().requires_grad_()
y = finufft_type2(points, v)
g = torch.ones(y.shape, dtype=y.dtype).cuda()
(r,) = torch.autograd.grad(y, v, g)
torch.testing.assert_close(
    r.cpu(), finufft_type1(points, g.cpu(), v.shape), atol=2e-4, rtol=2e-5
)
print("Native NUFFT backward passed")

spread = finufft_type1(points, samples, host.shape, spreadinterponly=True)
start = native_kernels.stats.to_py()
interp = finufft_type2(points, spread, spreadinterponly=True)
assert native_kernels.stats.readbacks == start["readbacks"]
assert native_kernels.stats.uploads == start["uploads"]
host_spread = finufft_type1(points, samples.cpu(), host.shape, spreadinterponly=True)
host_interp = finufft_type2(points, host_spread, spreadinterponly=True)
torch.testing.assert_close(interp.cpu(), host_interp, rtol=2e-5, atol=3e-4)
print("Native Pipe spreading and interpolation passed")

flags = torch.tensor([True, False, True, True, False])
torch.testing.assert_close(flags.cuda()[1::2].cpu(), flags[1::2])
assert x.isfinite().all() and not flags.cuda().all()
assert flags.cuda().any()
torch.testing.assert_close(x.abs().cpu(), host.abs())
print("Native boolean storage and reductions passed")

real = host.real.contiguous()
for operation in (
    torch.round,
    lambda x: x.amax(0),
    lambda x: x.amin(-1, keepdim=True),
    torch.mean,
    torch.sum,
    lambda x: x <= 0.1,
    lambda x: x == x.round(),
):
    torch.testing.assert_close(
        operation(real.cuda()).cpu(), operation(real), rtol=2e-5, atol=2e-5
    )
print("Native extrema, comparisons and reductions passed")

indices = torch.tensor([-(2**45), -(2**32), -1.5, 0, 3.75, 2**40], dtype=torch.float32)
idx = indices.cuda().long()
torch.testing.assert_close(idx.cpu(), indices.long())
torch.testing.assert_close(idx.float().cpu(), indices.long().float())
torch.testing.assert_close((idx[1:] - idx[:-1]).cpu(), indices.long().diff())
torch.testing.assert_close(
    ((idx >= -2) & (idx < 2)).cpu(), (indices.long() >= -2) & (indices.long() < 2)
)
torch.testing.assert_close((idx * 232 + 16).cpu(), indices.long() * 232 + 16)
a = x.new_ones(3, 5)
a.real.div_(2)
a.real.mul_(3)
torch.testing.assert_close(
    torch.cat([a, a], -1).cpu(), torch.full((3, 10), 1.5, dtype=x.dtype)
)
print("Native integer indices and strided updates passed")

j = torch.arange(5, device=x.device)
r = -1 * j % 5
torch.testing.assert_close(x.index_select(1, r).cpu(), host.index_select(1, r.cpu()))
torch.testing.assert_close(
    torch.where(x.real > 0, x.real, x.imag).cpu(),
    torch.where(host.real > 0, host.real, host.imag),
)
torch.testing.assert_close(
    torch.polar(x.abs(), x.real).cpu(), torch.polar(host.abs(), host.real)
)
torch.testing.assert_close(
    torch.round(x.real, decimals=3).cpu(), torch.round(host.real, decimals=3)
)
torch.testing.assert_close(
    torch.fft.hfftn(x).cpu(), torch.fft.hfftn(host), rtol=2e-5, atol=2e-4
)
z = x.clone()
torch.fft.ifftn(z, out=z)
torch.testing.assert_close(z.cpu(), torch.fft.ifftn(host))
z[:, 1:].copy_(x[:, :-1])
torch.testing.assert_close(z[:, 1:].cpu(), host[:, :-1])
print("Native indexing, conditional selection and Fourier output checks passed")

trajectory = points.cuda()
baseline = finufft_type2(trajectory.view(2, -1), x)
reads = native_kernels.stats.readbacks
again = finufft_type2(trajectory.view(2, -1), x)
assert native_kernels.stats.readbacks == reads
trajectory.add_(0.1)
updated = finufft_type2(trajectory.view(2, -1), x)
assert native_kernels.stats.readbacks == reads + 1
torch.testing.assert_close(baseline.cpu(), again.cpu())
torch.testing.assert_close(
    updated.cpu(), finufft_type2(points + 0.1, host), atol=2e-4, rtol=2e-5
)
print("Trajectory view reuse and mutation invalidation passed")

dest = torch.zeros(3, 7, dtype=torch.complex64)
positions = torch.tensor([3, 5, 3, 6]).expand(3, 4)
src = host[:3, :4]
answer = dest.cuda().scatter_add_(-1, positions.cuda(), src.cuda())
torch.testing.assert_close(answer.cpu(), dest.scatter_add_(-1, positions, src))
assert torch.equal(real.cuda().argmax(-1).cpu(), real.argmax(-1))
v = torch.tensor([1.0]).cuda()
reads = native_kernels.stats.readbacks
assert v.item() == 1 and bool(v)
assert native_kernels.stats.readbacks == reads + 1
v.view(()).zero_()
assert not bool(v)
print("Scatter accumulation and scalar alias checks passed")

values = torch.tensor([[2**38, -5, 9], [-(2**36), 11, 0]])
gpu_values = values.cuda().T
assert torch.equal(gpu_values.amax(1).cpu(), values.T.amax(1))
assert torch.equal(
    gpu_values.amin((0, 1), keepdim=True).cpu(), values.T.amin((0, 1), keepdim=True)
)
for shifts, axes in [((2, -1), (0, -1)), ((3,), ()), ((0,), (1,))]:
    ref = values.float()
    assert torch.equal(
        torch.roll(ref.cuda(), shifts, axes).cpu(), torch.roll(ref, shifts, axes)
    )
print("Integer extrema and roll passed")

for threshold in (-0.5, 1e-6, 2.0**38):
    assert torch.equal((gpu_values <= threshold).cpu(), values.T <= threshold)

flags = torch.tensor([[False, True], [True, True]])
gpu_flags = flags.cuda()
assert torch.equal((~gpu_flags.any(-1)).cpu(), ~flags.any(-1))
assert torch.equal(gpu_flags.all(0, keepdim=True).cpu(), flags.all(0, keepdim=True))


x = torch.tensor([[0.5, -1.0], [2.0, -3.0]])
gpu = x.cuda()
for dim in [None, 0, -1]:
    for keep in [False, True]:
        expected = torch.aminmax(x, dim=dim, keepdim=keep)
        actual = torch.aminmax(gpu, dim=dim, keepdim=keep)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a.cpu(), b)
assert torch.allclose(gpu, gpu)
assert not torch.allclose(gpu, gpu + 1)
longs = torch.tensor([[2**34, -3], [4, 2]])
g = longs.cuda()
g[:, 0].zero_()
longs[:, 0].zero_()
assert torch.equal(g.cpu(), longs)
assert x.cuda().new_zeros((), dtype=torch.int64).item() == 0
for y in [x, x + 1j]:
    for fn in [torch.add, torch.sub, torch.mul, torch.div]:
        torch.testing.assert_close(fn(g, y.cuda()).cpu(), fn(longs, y), equal_nan=True)
        if fn != torch.div:
            torch.testing.assert_close(fn(y.cuda(), g).cpu(), fn(y, longs))

torch.testing.assert_close(torch.maximum(gpu, gpu.T).cpu(), torch.maximum(x, x.T))

a = torch.tensor([1.0, -2.0]).cuda()
n = native_kernels.stats.readbacks
for _ in range(4):
    assert (a[:1] >= 0).all()
assert native_kernels.stats.readbacks == n + 1
assert not (a[1:] >= 0).all()
assert not (a[:1] >= 2).all()
view = a[:1]
assert (view >= 0).all()
a.mul_(-1)
assert not (view >= 0).all()
assert (a[1:] >= 0).all()
for dtype in (torch.float32, torch.complex64):
    x = torch.randn(20, 1, 14, dtype=dtype)
    y = torch.randn(20, 14, 14, dtype=dtype).transpose(-1, -2)
    torch.testing.assert_close(torch.bmm(x.cuda(), y.cuda()).cpu(), torch.bmm(x, y))
    torch.testing.assert_close(
        torch.mm(x[2].cuda(), y[2].cuda()).cpu(), torch.mm(x[2], y[2])
    )
    if x.is_complex():
        torch.testing.assert_close(x.cuda().angle().cpu(), x.angle())


host = torch.randn(4, 9)
gpu = host.cuda()
window = gpu.unfold(-1, 3, 2)
assert torch.ops.webgpu.buffer_id(window) == torch.ops.webgpu.buffer_id(gpu)
torch.testing.assert_close(window.cpu(), host.unfold(-1, 3, 2))
assert torch.equal((gpu_flags * gpu_flags).cpu(), flags * flags)

# A scalar cached for one element must never answer for a different view.
bits = torch.tensor([True, False]).cuda()
assert bits[0].item()
assert not bits[1:].all()
bits[0].zero_()
assert not bits[0].item()
print("Scalar comparisons, matrix products and overlapping views passed")

# Compare general convolution dispatch with the CPU for each spatial rank.
for rank, convolve in enumerate((torch.conv1d, torch.conv2d, torch.conv3d), 1):
    signal = torch.randn(2, 2, *([8] * rank))
    weight = torch.randn(3, 2, *([3] * rank))
    bias = torch.randn(3)
    options = dict(stride=2, padding=1, dilation=2)
    result = convolve(signal.cuda(), weight.cuda(), bias.cuda(), **options)
    reference = convolve(signal, weight, bias, **options)
    torch.testing.assert_close(result.cpu(), reference, rtol=2e-5, atol=2e-5)
print("WebGPU convolution checks passed")
signal = torch.randn(4, 2, 16)
kernel = torch.randn(3, 2, 5)
torch.testing.assert_close(
    torch.conv1d(signal.cuda(), kernel.cuda()).cpu(), torch.conv1d(signal, kernel)
)
