"""Check CPU tensor ownership across repeated GPU staging-buffer reuse."""

import numpy as np
import torch

if torch.cuda.is_available():
    saved = []
    for shape in [(2, 5, 6), (2, 5, 6), (3, 5, 11), (1, 2, 3)]:
        x = torch.randn(*shape, dtype=torch.complex64).transpose(-2, -1).conj()
        ref = np.fft.fftn(x.resolve_conj().numpy(), axes=(0, 2), norm="ortho")
        y = torch.fft.fftn(x.cuda(), dim=(0, 2), norm="ortho")
        saved.append((y, ref))
        z = torch.fft.ifftn(y, dim=(0, 2), norm="ortho")
        torch.testing.assert_close(z.cpu(), x, rtol=2e-5, atol=2e-5)
    for actual, expected in saved:
        np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2e-5, atol=2e-5)
    print("WebGPU FFT staging and output ownership passed")
