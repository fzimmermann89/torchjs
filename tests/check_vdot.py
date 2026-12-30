"""Check the fast dot product against a high-precision reference and verify gradient handling."""

import torch

before = torch.vdot.fast_calls
for dtype in (torch.float32, torch.complex64):
    x = torch.randn(100003, dtype=dtype)[1::2]
    y = torch.randn_like(x).conj()
    wide = torch.complex128 if x.is_complex() else torch.float64
    expected = (x.to(wide).conj() * y.to(wide)).sum().to(dtype)
    torch.testing.assert_close(torch.vdot(x, y), expected)
    x.requires_grad_()
    torch.vdot(x, y).real.backward()
    torch.testing.assert_close(x.grad, y)
assert torch.vdot.fast_calls == before + 2
print("Long vdot and gradient fallback passed")
