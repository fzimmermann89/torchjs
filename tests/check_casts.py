"""Cross-dtype transfers and strided assignments must stay on the GPU."""

import native_kernels
import torch

dtypes = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)


def check(src, targets):
    device = src.cuda().T
    before = native_kernels.stats.readbacks
    outputs = [device.to(dtype) for dtype in targets]
    assert native_kernels.stats.readbacks == before
    for actual, dtype in zip(outputs, targets, strict=True):
        torch.testing.assert_close(
            actual.cpu(), src.T.to(dtype), rtol=0, atol=0, equal_nan=True
        )


check(torch.tensor([[2**60 + 45, -(2**63), 2**63 - 1], [1, 0, -(2**35)]]), dtypes)
check(
    torch.tensor(
        [[0.0, -2.25, 1.0], [1e-20, 1.234567890123, 65504.0]], dtype=torch.float64
    ),
    dtypes,
)
check(
    torch.tensor([[complex(0, 3), complex(-2, 1)]]),
    (torch.bool, torch.float32, torch.complex128),
)
for dtype in dtypes:
    src = torch.arange(-7, 8).to(dtype).view(3, 5)
    check(src, (torch.float32, torch.float64))
    target = torch.zeros(3, 5, dtype=torch.complex64)
    moved = target.cuda()
    moved.real.copy_(src.cuda())
    target.real.copy_(src)
    torch.testing.assert_close(moved.cpu(), target, rtol=0, atol=0)
for dtype in dtypes:
    x = torch.arange(-7, 9).reshape(4, 4).to(dtype)
    y = x.T
    torch.testing.assert_close(
        torch.isclose(x.cuda(), y.cuda()).cpu(), torch.isclose(x, y)
    )

for values in (
    torch.tensor([2**61, 2**61 + 1, -(2**62), -(2**62) + 1]),
    torch.tensor(
        [1, 1 + 2**-50, 1e-260, 1e260, torch.inf, torch.nan], dtype=torch.double
    ),
    torch.tensor([1 + 2j, 1 - 2j, 1 + 2.00001j], dtype=torch.cdouble),
):
    for tol in (0.0, 1e-10):
        opts = dict(atol=0.0, rtol=tol, equal_nan=True)
        a = values.cuda()
        torch.testing.assert_close(
            torch.isclose(a[:, None], a, **opts).cpu(),
            torch.isclose(values[:, None], values, **opts),
        )
