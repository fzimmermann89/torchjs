"""Check numerical results for MR2 signal models, Fourier transforms and conjugate gradients."""

import numpy as np
import mr2
import torch
from mr2.operators import FastFourierOp
from mr2.algorithms.optimizers import cg
from mr2.operators.models import (
    MonoExponentialDecay,
    InversionRecovery,
    SaturationRecovery,
)

print("MR2", mr2.__version__)
a = torch.randn(2, 15, 16, dtype=torch.complex64)
f = FastFourierOp(dim=(-2, -1), recon_matrix=(15, 16), encoding_matrix=(18, 19))
(b,) = f(a)
padded = np.pad(a.numpy(), ((0, 0), (2, 1), (1, 2)))
dims = (-2, -1)
expected = np.fft.fftshift(
    np.fft.fftn(np.fft.ifftshift(padded, axes=dims), axes=dims, norm="ortho"), axes=dims
)
np.testing.assert_allclose(b.numpy(), expected, atol=5e-5)
np.testing.assert_allclose(f.H(b)[0].numpy(), a.numpy(), atol=5e-5)
(solution,) = cg(lambda x: (x * 2,), a, max_iterations=3)
np.testing.assert_allclose(solution.numpy(), a.numpy() / 2, atol=1e-5)
for cls, offset, scale in [
    (MonoExponentialDecay, 0, 1),
    (InversionRecovery, 1, -2),
    (SaturationRecovery, 1, -1),
]:
    (result,) = cls([0.0, 1.0])(torch.tensor(2.0), torch.tensor(1.0))
    np.testing.assert_allclose(
        result.numpy(), 2 * (offset + scale * np.exp(-np.arange(2))), atol=1e-6
    )

from pytorch_finufft.functional import finufft_type1, finufft_type2

points = torch.tensor([[0.0, np.pi / 2, -np.pi / 2]])
modes = torch.tensor([1.0, 2.0, 3.0], dtype=torch.complex64)
values = finufft_type2(points, modes)
np.testing.assert_allclose(values.numpy(), [6, 2 - 2j, 2 + 2j], atol=1e-6)
np.testing.assert_allclose(
    torch.vdot(values, values),
    torch.vdot(modes, finufft_type1(points, values, (3,))),
    atol=1e-5,
)
print("Numerical checks passed")
