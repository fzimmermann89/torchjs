"""Max pooling values, indices and gradients for overlapping and dilated windows."""

import native_kernels
import torch
from torch.nn import functional as F


def compare(x, **options):
    x = x.detach().requires_grad_()
    gpu = x.detach().cuda().requires_grad_()
    y, indices = F.max_pool2d(x, return_indices=True, **options)
    grad = torch.randn_like(y)
    (dx,) = torch.autograd.grad(y, x, grad)
    seed = grad.cuda()
    reads = native_kernels.stats.readbacks
    result, saved = F.max_pool2d(gpu, return_indices=True, **options)
    (actual,) = torch.autograd.grad(result, gpu, seed)
    assert native_kernels.stats.readbacks == reads
    torch.testing.assert_close(result.detach().cpu(), y.detach(), equal_nan=True)
    torch.testing.assert_close(saved.cpu(), indices)
    torch.testing.assert_close(actual.cpu(), dx)


torch.manual_seed(621)
x = torch.randn(2, 3, 9, 8)
compare(x, kernel_size=2)
compare(x[0], kernel_size=(3, 2), stride=1, padding=1)
compare(
    x,
    kernel_size=(2, 3),
    stride=(3, 2),
    padding=(1, 1),
    dilation=(2, 1),
    ceil_mode=True,
)
compare(
    torch.tensor(
        [
            [
                [float("nan"), 1, float("nan")],
                [3, 3, 3],
                [-torch.inf, -torch.inf, -torch.inf],
            ]
        ]
    ),
    kernel_size=2,
    stride=1,
    padding=1,
)

# Transpose after upload to exercise non-contiguous strides. The scalar
# reduction also supplies a broadcast gradient to the backward kernel.
gx = x.cuda().transpose(-1, -2).requires_grad_()
hx = x.transpose(-1, -2).requires_grad_()
for data in (gx, hx):
    F.max_pool2d(data, 3, stride=1).sum().backward()
torch.testing.assert_close(gx.grad.cpu(), hx.grad)
print("WebGPU max pooling passed")
