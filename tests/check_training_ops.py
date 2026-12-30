"""Compare WebGPU normalization, probabilities and activation gradients with CPU."""

import copy

import native_kernels
import torch
from torch import nn
from torch.nn import functional as F


def compare(op, *inputs):
    host = [x.detach().requires_grad_() for x in inputs]
    gpu = [x.detach().cuda().requires_grad_() for x in inputs]
    ref = op(*host)
    grad = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, host, grad)
    seed = grad.cuda()
    reads = native_kernels.stats.readbacks
    y = op(*gpu)
    actual = torch.autograd.grad(y, gpu, seed)
    assert native_kernels.stats.readbacks == reads
    for result, target in zip((y, *actual), (ref, *expected), strict=True):
        torch.testing.assert_close(
            result.detach().cpu(), target.detach(), atol=2e-5, rtol=2e-5
        )


torch.manual_seed(73)
x = torch.randn(4, 3, 5).transpose(0, 1)
compare(
    lambda a, w, b: F.layer_norm(a, (4, 5), w, b),
    x,
    torch.randn(4, 5),
    torch.randn(4, 5),
)
compare(lambda a: F.layer_norm(a, (5,)), x)
compare(lambda a: F.softmax(a, dim=-1), x * 100)
compare(lambda a: F.log_softmax(a, dim=1), x)
compare(F.gelu, x)
compare(lambda a: F.gelu(a, approximate="tanh"), x)
compare(torch.tanh, x)
compare(lambda a: F.leaky_relu(a, negative_slope=0.2), x)
for activation in (F.relu, F.silu, F.leaky_relu):
    compare(lambda a, fn=activation: fn(a * 1.1, inplace=True), x)
masked = torch.tensor([[-torch.inf, -torch.inf], [1.0, -torch.inf]])
torch.testing.assert_close(
    torch.ops.aten._safe_softmax(masked.cuda(), -1).cpu(),
    torch.ops.aten._safe_softmax(masked, -1),
)
print("WebGPU layer normalization, softmax and activations passed")


norm = nn.BatchNorm2d(3)
gpu_norm = copy.deepcopy(norm).cuda()
for training in (True, False):
    norm.train(training)
    gpu_norm.train(training)
    data = torch.randn(4, 3, 7, 5, requires_grad=True)
    gpu_input = data.detach().cuda().requires_grad_()
    target = torch.randn_like(data)
    expected = norm(data)
    actual = gpu_norm(gpu_input)
    expected.backward(target)
    actual.backward(target.cuda())
    for result, ref in (
        (actual, expected),
        (gpu_input.grad, data.grad),
        (gpu_norm.weight.grad, norm.weight.grad),
        (gpu_norm.bias.grad, norm.bias.grad),
        (gpu_norm.running_mean, norm.running_mean),
        (gpu_norm.running_var, norm.running_var),
    ):
        torch.testing.assert_close(
            result.detach().cpu(), ref.detach(), atol=2e-5, rtol=2e-5
        )
