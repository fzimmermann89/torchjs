"""Transfers through ATen, including direct C++ callers and storage aliases."""

import torch

for dtype in (torch.float32, torch.int64, torch.bool, torch.float16, torch.complex64):
    host = torch.arange(8).to(dtype)
    data = host.cuda()
    dest = torch.empty_like(host)
    dest.copy_(data)
    torch.testing.assert_close(dest, host)
    torch.testing.assert_close(
        torch.from_numpy(data[1::2].numpy(force=True)), host[1::2]
    )
    view = data[1:]
    data.resize_(3)
    data.resize_(16)
    torch.testing.assert_close(data[:8].cpu(), host)
    data[1:8].copy_(host.flip(0)[1:])
    torch.testing.assert_close(view.cpu(), host.flip(0)[1:])

host = torch.randn(4, 3, requires_grad=True)
x = host.cuda().T
y = x.cpu().square().sum()
y.backward()
torch.testing.assert_close(host.grad, 2 * host)

for shape, fmt in [
    ((2, 3, 5, 7), torch.channels_last),
    ((2, 3, 5, 7, 9), torch.channels_last_3d),
]:
    x = torch.randn(shape)
    value = x.cuda().to(memory_format=fmt)
    assert value.is_contiguous(memory_format=fmt)
    torch.testing.assert_close(value.cpu(), x)
    flat = torch.randn(x.numel(), device="cuda")
    flat.resize_as_(value, memory_format=torch.preserve_format)
    assert flat.is_contiguous(memory_format=fmt)

x = torch.randn(5, 3, dtype=torch.complex64)
data = x.cuda()
torch.add(data, data.conj(), out=data)
torch.testing.assert_close(data.cpu(), x + x.conj())

for dtype in (
    torch.float32,
    torch.int64,
    torch.bool,
    torch.float16,
    torch.complex64,
    torch.uint8,
    torch.float64,
):
    x = torch.arange(20).reshape(4, 5).to(dtype)
    data = x.cuda().T[::2]
    torch.testing.assert_close(data.flip((0, -1)).cpu(), x.T[::2].flip((0, -1)))
    out = torch.empty(0, dtype=torch.long, device=data.device)
    torch.nonzero(data, out=out)
    torch.testing.assert_close(out.cpu(), torch.nonzero(x.T[::2]))
    if not dtype.is_floating_point and not dtype.is_complex:
        torch.testing.assert_close(data.sum(1).cpu(), x.T[::2].sum(1))

x = torch.randn(2, 7, 3)
for t in (x, x.cuda()):
    t.requires_grad_()
    t.unfold(1, 3, 2).sum().backward()
    torch.testing.assert_close(t.grad.cpu(), x.grad)

values = torch.tensor([-(2**62), -4, 0, 2**62])
for bounds in [(-(2**54), 2**54 + 1), (None, -1), (2, None), (4, 1)]:
    torch.testing.assert_close(
        values.cuda().clamp(*bounds).cpu(), values.clamp(*bounds)
    )

for dtype in (torch.float64, torch.complex128, torch.uint8, torch.int64):
    tiny = 1e-100 if dtype.is_floating_point or dtype.is_complex else 1
    x = torch.tensor([[tiny, tiny], [0, 0]], dtype=dtype)
    for op in (torch.all, torch.any):
        torch.testing.assert_close(op(x.cuda(), 1).cpu(), op(x, 1))
