"""One Adam update on MR2 networks, compared with CPU autograd."""

import copy

import native_kernels
import torch
from mr2.nn.nets import BasicCNN, UNet


def step(model, data, cond, target):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=False)
    before = native_kernels.stats.readbacks
    output = model(data, cond=cond)
    loss = (output - target).square().mean()
    loss.backward()
    optimizer.step()
    assert native_kernels.stats.readbacks == before
    return output.detach()


def compare(model, x, cond=None):
    gpu = copy.deepcopy(model).cuda()
    target = torch.randn_like(x)
    data = x.cuda().requires_grad_()
    gpu_cond = None if cond is None else cond.cuda().requires_grad_()
    actual = step(gpu, data, gpu_cond, target.cuda())
    expected = step(
        model,
        x.requires_grad_(),
        None if cond is None else cond.requires_grad_(),
        target,
    )
    options = dict(atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(actual.cpu(), expected, **options)
    torch.testing.assert_close(data.grad.cpu(), x.grad, **options)
    if cond is not None:
        torch.testing.assert_close(gpu_cond.grad.cpu(), cond.grad, **options)
    for param, result in zip(model.parameters(), gpu.parameters(), strict=True):
        assert result.grad is not None
        torch.testing.assert_close(result.grad.cpu(), param.grad, **options)
    print(type(model).__name__, "forward and backward passed")


torch.manual_seed(19)
compare(
    BasicCNN(
        n_dim=2, n_channels_in=1, n_channels_out=1, norm="layer", n_features=(8, 8)
    ),
    torch.randn(2, 1, 16, 16),
)
compare(
    UNet(
        n_dim=2,
        n_channels_in=1,
        n_channels_out=1,
        attention_depths=(-1,),
        n_features=(4, 6, 8),
        n_heads=2,
        cond_dim=32,
        encoder_blocks_per_scale=1,
    ),
    torch.randn(1, 1, 16, 16),
    torch.randn(1, 32),
)
