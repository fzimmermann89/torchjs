"""Spatial resampling and padding gradients against PyTorch CPU."""

from functools import partial

import torch
from torch.nn import functional as F


def compare(x, op):
    y = op(x)
    grad = torch.randn_like(y)
    gpu = x.detach().cuda().requires_grad_()
    out = op(gpu)
    torch.testing.assert_close(out.cpu(), y, atol=2e-5, rtol=2e-5)
    (dx,) = torch.autograd.grad(out, gpu, grad.cuda())
    (expected,) = torch.autograd.grad(y, x, grad)
    torch.testing.assert_close(dx.cpu(), expected, atol=2e-5, rtol=2e-5)


for rank, mode in enumerate(("linear", "bilinear", "trilinear"), 1):
    x = torch.randn(2, 3, *(4, 5, 6)[:rank], requires_grad=True)
    size = (7, 3, 8)[:rank]
    for align in (False, True):
        compare(x, partial(F.interpolate, size=size, mode=mode, align_corners=align))
    compare(x, partial(F.interpolate, size=size, mode="nearest"))
    compare(x, partial(F.pad, pad=(1, 2) * rank, mode="replicate"))
