"""Check wavelet transforms and denoising across spatial ranks."""

import torch
import numpy as np
from mr2.operators import WaveletOp
from mr2.algorithms.denoising import wavelet_denoising

for rank in [1, 2, 3]:
    shape = (12,) * rank
    dims = tuple(range(-rank, 0))
    op = WaveletOp(domain_shape=shape, dim=dims, wavelet_name="db2", level=1)
    x = torch.randn(2, *shape, dtype=torch.complex64)
    (coeffs,) = op(x)
    (restored,) = op.H(coeffs)
    np.testing.assert_allclose(restored.numpy(), x.numpy(), atol=3e-6)
    denoised = wavelet_denoising(
        x,
        regularization_weight=0.1,
        regularization_dim=dims,
        wavelet_name="db2",
        level=1,
    )
    assert 0 < denoised.abs().square().sum() < x.abs().square().sum()
print("Wavelet transforms and denoising passed")
