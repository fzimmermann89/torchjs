"""Check batched complex matrix-vector products against PyTorch."""

import torch


def check_matvec():
    torch.manual_seed(19)
    a = torch.randn(2, 8, 16, 1024, dtype=torch.complex64)
    x = torch.randn(2, 16, 1024, dtype=torch.complex64)
    equation = "...ijb,...jb->...ib"
    for i in range(3):
        if i == 2:
            a.numpy()[0, 0, 0] += 1
        expected = torch.einsum(equation, a, x)
        actual = torch.einsum(equation, a.cuda(), x.cuda()).cpu()
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
        x.mul_(0.85)
    batched = torch.vmap(lambda m, v: torch.einsum(equation, m, v))
    m = a.unsqueeze(0)
    v = x.unsqueeze(0)
    torch.testing.assert_close(
        batched(m.cuda(), v.cuda())[0].cpu(),
        torch.einsum(equation, a, x),
        rtol=2e-5,
        atol=1e-5,
    )
    x.requires_grad_()
    assert torch.einsum(equation, a, x).requires_grad


check_matvec()
print("Complex WebGPU batched matrix-vector contractions passed")
