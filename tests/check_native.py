"""Check PyTorch device availability, gradients and MR2 neural network layers."""

import torch
from torch import nn

if not torch.cuda.is_available():
    assert torch.cuda.device_count() == 0
    try:
        torch.ones(1).cuda()
    except (RuntimeError, AssertionError):
        pass
    else:
        raise AssertionError("CUDA unexpectedly succeeded on the CPU worker")

print(torch.__version__, torch._C.__file__)
model = nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(16, 2))
image = torch.randn(3, 1, 4, 4, requires_grad=True)
loss = model(image).square().mean()
loss.backward()
assert image.grad is not None
assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
print("Convolution, linear layer and backward passed")

from mr2.nn import AxialRoPE
from torchvision.transforms.functional import center_crop

x = torch.randn(1, 2, 3, 4, 8)
(rotated,) = AxialRoPE()(x)
torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))
assert center_crop(x, [2, 2]).shape[-2:] == (2, 2)


# Exercise both contiguous and strided short reductions in the Wasm build.
torch.manual_seed(7)
for dtype in (torch.float32, torch.complex64):
    x = torch.randn(31, 35, 17, dtype=dtype)
    for a in (
        x[:, :, :14],
        x.unfold(0, 5, 1),
        x.unfold(1, 6, 2),
        x[:, :1, :1].expand(31, 35, 3),
        x[..., 0:1],
        x[..., 2:8].transpose(0, 1),
        x.conj().unfold(0, 3, 1),
    ):
        expected = sum(a.unbind(-1))
        torch.testing.assert_close(a.sum(-1), expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(
            a.mean(-1, True), expected.unsqueeze(-1) / a.shape[-1], atol=2e-6, rtol=2e-6
        )
    x.requires_grad_()
    x.unfold(1, 3, 1).mean(-1).real.sum().backward()
    torch.testing.assert_close(x.grad[:, 2:-2, :], torch.ones_like(x.grad[:, 2:-2, :]))
print("short reduction checks passed")
