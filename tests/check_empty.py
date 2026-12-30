"""Empty WebGPU operations preserve ATen broadcasting, dtype and reduction identities."""

import native_kernels
import torch


def compare(fn, *inputs):
    expected = fn(*inputs)
    args = [x.cuda() for x in inputs]
    before = native_kernels.stats.readbacks
    actual = fn(*args)
    assert actual.device.type == "webgpu"
    assert native_kernels.stats.readbacks == before
    torch.testing.assert_close(actual.cpu(), expected, equal_nan=True)


empty = torch.empty(2, 0, 3)
for op in (torch.add, torch.eq, torch.isclose):
    compare(op, empty, torch.ones(3))
    compare(op, torch.ones(1, 3), empty)
for op in (
    torch.abs,
    torch.isfinite,
    torch.sum,
    torch.mean,
    torch.all,
    torch.any,
    lambda x: x.sum(1, keepdim=True),
    lambda x: x.mean(-2),
    lambda x: x.all(1),
    lambda x: x.any(0),
    lambda x: x.amin(2),
    lambda x: x.add_(2),
    lambda x: torch.linalg.vector_norm(x, dim=1),
):
    compare(op, empty)
compare(torch.mm, torch.empty(4, 0), torch.empty(0, 3))
compare(torch.bmm, torch.empty(2, 4, 0), torch.empty(2, 0, 3))
compare(torch.vdot, torch.empty(0), torch.empty(0))
compare(
    torch.isclose, torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64)
)
compare(torch.sum, torch.empty(0, dtype=torch.int32))
compare(torch.mean, torch.empty(0, dtype=torch.complex64))
for operation in (lambda x: x.amin(1), lambda x: x + torch.ones(4, device=x.device)):
    try:
        operation(empty.cuda())
    except (IndexError, RuntimeError):
        pass
    else:
        raise AssertionError("Invalid empty operation succeeded")
