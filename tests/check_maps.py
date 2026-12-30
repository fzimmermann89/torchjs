"""Verify stock coil estimation and writable GPU views against PyTorch."""

import torch
from mr2.algorithms.csm.walsh import walsh
from native_kernels import stats


@torch.no_grad()
def check_maps():
    torch.manual_seed(47)
    x = torch.randn(2, 4, 1, 13, 17, dtype=torch.complex64)
    x[1].zero_()  # Exercises the zero-norm branch and its first-channel fallback.
    estimate = torch.vmap(lambda image: walsh(image, 3, align_phase=True))
    expected = estimate(x)
    data = x.cuda()
    before = stats.readbacks
    actual = estimate(data)
    assert stats.readbacks == before
    torch.testing.assert_close(actual.cpu(), expected, rtol=5e-4, atol=1e-4)

    source = torch.zeros(3, 5).cuda()
    a, b = torch.zeros_like(source), torch.zeros_like(source)
    a[:, 1].fill_(2)
    a[:, 3].copy_(a[:, 1])
    target = torch.zeros(3, 5)
    target[:, 1] = target[:, 3] = 2
    torch.testing.assert_close(a.cpu(), target)
    torch.testing.assert_close(b.cpu(), torch.zeros_like(target))
    print("WebGPU batched coil estimation and view assignment passed")


check_maps()
