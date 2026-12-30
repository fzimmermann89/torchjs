"""Check the coil-combined images produced by iterative.py against native MR2."""

import numpy as np
import torch
from torch.nn.functional import conv1d, pad

for image, mean, center in [
    (combined, 2.7250071, 4.700291 - 0.952987j),
    (iterative, 2.9341683, 4.199052 - 0.614911j),
]:
    assert image.shape == (176, 232)
    assert image.dtype == torch.complex64
    np.testing.assert_allclose(image.abs().mean().item(), mean, rtol=1e-4)
    np.testing.assert_allclose(image[88, 116].item(), center, atol=1e-3)

# Even-width 'same' pads on the right. Complex kernels are not conjugated.
x = torch.tensor([[1j, 2 + 0j, 3j]])
kernel = torch.tensor([[[1j, 1 + 0j]]])
np.testing.assert_allclose(conv1d(x, kernel, padding="same").numpy(), [[1, 5j, -3]])
np.testing.assert_array_equal(pad(x, (1, 1), "reflect").numpy(), [[2, 1j, 2, 3j, 2]])
x = torch.arange(10, dtype=torch.float32).reshape(2, 5)
kernel = torch.ones(2, 1, 2)
np.testing.assert_allclose(
    conv1d(x, kernel, groups=2, dilation=2, stride=2).numpy(), [[2, 6], [12, 16]]
)
print("Walsh, iterative SENSE and filter checks passed")
