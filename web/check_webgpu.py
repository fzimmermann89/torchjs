"""Ordinary PyTorch transfers and factories on the browser device."""

import torch
from mr2.data import DcfData


assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert torch.cuda.current_device() == 0

x = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
y = x.cuda()
print("Device", y.device)
assert y.device == torch.device("webgpu:0")
assert y.cuda() is y
assert not x.is_cuda and x.device.type == "cpu"
dcf = DcfData(data=torch.arange(3.0).reshape(1, 1, 1, 1, 3))
assert dcf.cuda().data.device == y.device
torch.testing.assert_close(dcf.to("cuda").cpu().data, dcf.data)
torch.testing.assert_close(y.new_full((3,), 2).cpu(), torch.full((3,), 2.0))
torch.testing.assert_close(y.new_ones((2,)).cpu(), torch.ones(2))
torch.testing.assert_close(y.new_zeros((2,)).cpu(), torch.zeros(2))

for z in (
    x.cuda(0, True),
    x.to("cuda"),
    x.to(0),
    x.to(torch.device("cuda:0")),
    x.to(device="cuda"),
    x.to(y),
):
    assert z.device == y.device
    torch.testing.assert_close(z.cpu(), x)
for z in (
    torch.ones(3, device="cuda:0"),
    torch.ones_like(x, device="cuda"),
    torch.tensor([1.0], device="cuda"),
    torch.rand(3, device=y.device),
):
    assert z.device == y.device
for move in (
    lambda: x.cuda(1),
    lambda: x.to("cuda:1"),
    lambda: torch.ones(3, device="cuda:1"),
):
    try:
        move()
    except ValueError:
        pass
    else:
        raise AssertionError("Only one GPU should be available")
