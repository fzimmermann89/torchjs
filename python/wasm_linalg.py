"""Use the wheel's LAPACK solve because the BLAS triangular kernel is absent."""

import torch


def solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None):
    if unitriangular:
        matrix = A.triu(1) if upper else A.tril(-1)
        matrix = matrix + torch.eye(A.size(-1), device=A.device, dtype=A.dtype)
    else:
        matrix = A.triu() if upper else A.tril()
    return torch.linalg.solve(matrix, B, left=left, out=out)


torch.linalg.solve_triangular = solve_triangular


def install_vdot(kernel):
    """Accelerate long host vectors without changing the model's chunk size."""
    from functools import wraps
    import numpy as np

    native = torch.vdot

    @wraps(native)
    def vdot(input, other, *, out=None):
        if (
            out is None
            and type(input) is type(other) is torch.Tensor
            and input.device.type == other.device.type == "cpu"
            and input.dtype == other.dtype
            and input.dtype in (torch.float32, torch.complex64)
            and input.ndim == other.ndim == 1
            and input.shape == other.shape
            and input.numel() > 4096
            and input.layout == other.layout == torch.strided
            and not (
                torch.is_grad_enabled() and (input.requires_grad or other.requires_grad)
            )
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
        ):

            def array(x):
                return (
                    x.detach()
                    .resolve_conj()
                    .resolve_neg()
                    .contiguous()
                    .numpy()
                    .view(np.float32)
                )

            real, imag = kernel(array(input), array(other), input.is_complex())
            vdot.fast_calls += 1
            return input.new_tensor(complex(real, imag) if input.is_complex() else real)
        return native(input, other, out=out)

    vdot.fast_calls = 0
    torch.vdot = vdot
