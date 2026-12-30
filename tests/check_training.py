"""Compare complete MR2 training steps with the same model on the CPU."""

import copy

import torch
from mr2.nn import ResBlock


def train_block(model, x, optim):
    optimizer = optim(model.parameters(), lr=0.05, foreach=False)
    on_gpu = x.device.type == "webgpu"
    if on_gpu:
        from native_kernels import stats

    losses = []
    for _ in range(3):
        if on_gpu:
            reads = stats.readbacks
        optimizer.zero_grad(set_to_none=True)
        x.grad = None
        loss = (model(x) - x.detach() * 0.8).square().mean()
        loss.backward()
        optimizer.step()
        if on_gpu:
            assert stats.readbacks == reads, "Unexpected readback during training"
        losses.append(loss.detach().cpu().item())
    print("MR2 ResBlock", optim.__name__, x.device, losses)
    assert losses[-1] < losses[0]


for optim in (torch.optim.SGD, torch.optim.Adam):
    torch.manual_seed(19)
    model = ResBlock(2, 4, 4, 0)
    x = torch.randn(2, 4, 8, 7, requires_grad=True)
    if torch.cuda.is_available():
        gpu = copy.deepcopy(model).cuda()
        gx = x.detach().cuda().requires_grad_()
        train_block(gpu, gx, optim)
    train_block(model, x, optim)
    if torch.cuda.is_available():
        for a, b in zip([gx, *gpu.parameters()], [x, *model.parameters()], strict=True):
            assert a.device.type == "webgpu" and a.grad is not None
            torch.testing.assert_close(a.grad.cpu(), b.grad, atol=2e-5, rtol=2e-4)
            torch.testing.assert_close(
                a.detach().cpu(), b.detach(), atol=2e-5, rtol=2e-4
            )

if torch.cuda.is_available():
    values = torch.tensor([1.0, float("inf"), float("nan")])
    torch.testing.assert_close(values.cuda().isnan().cpu(), values.isnan())
