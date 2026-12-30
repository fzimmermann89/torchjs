"""Compare ATen convolution gradients across spatial ranks and stride remainders."""

import torch


def derivatives(conv, x, weight, bias, grad):
    inputs = [t.requires_grad_() for t in (x, weight, bias)]
    y = conv(*inputs, padding=2, stride=2, dilation=2)
    return y, *torch.autograd.grad(y, inputs, grad)


torch.manual_seed(39)
for rank in (1, 2, 3):
    conv = getattr(torch, f"conv{rank}d")
    x = torch.randn(2, 2, *(6, 7, 8)[:rank])
    w = torch.randn(3, 2, *([3] * rank))
    bias = torch.randn(3)
    grad = torch.randn_like(conv(x, w, bias, padding=2, stride=2, dilation=2))
    gpu = derivatives(conv, x.cuda(), w.cuda(), bias.cuda(), grad.cuda())
    cpu = derivatives(conv, x, w, bias, grad)
    for result, ref in zip(gpu, cpu, strict=True):
        torch.testing.assert_close(
            result.detach().cpu(), ref.detach(), atol=2e-5, rtol=2e-5
        )
