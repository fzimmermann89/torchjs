"""Depthwise convolution values and gradients with one filter per channel."""

import native_kernels
import torch


def check(rank, stride, dilation):
    conv = getattr(torch, f"conv{rank}d")
    x = torch.randn(2, 4, *(10, 9, 8)[:rank])
    w = torch.randn(4, 1, *(3, 2, 3)[:rank])
    b = torch.randn(4)
    options = {"groups": 4, "padding": 1, "stride": stride, "dilation": dilation}

    def inputs(tensors):
        a, kernel, bias = tensors
        if rank > 1:
            a = a.transpose(-1, -2)
            kernel = kernel.transpose(-1, -2)
        return tuple(t.requires_grad_() for t in (a, kernel, bias))

    gpu = inputs((x.cuda(), w.cuda(), b.cuda()))
    host = inputs((x, w, b))
    ref = conv(*host, **options)
    grad = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, host, grad)
    seed = grad.cuda()
    reads = native_kernels.stats.readbacks
    y = conv(*gpu, **options)
    actual = torch.autograd.grad(y, gpu, seed)
    assert native_kernels.stats.readbacks == reads
    for result, target in zip((y, *actual), (ref, *expected), strict=True):
        torch.testing.assert_close(
            result.detach().cpu(), target.detach(), atol=1e-4, rtol=2e-5
        )


torch.manual_seed(994)
for ndim in (1, 2, 3):
    check(ndim, 1, 1)
    check(ndim, (2, 1, 2)[:ndim], (2, 2, 1)[:ndim])
print("Depthwise convolution and gradients passed")
