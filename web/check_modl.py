"""Run a residual Torch CNN on the same device as the image."""

from hashlib import sha256

import torch
from modl import MoDL
from pyodide.http import pyfetch

response = await pyfetch("modl-fastmri.f32")
if response.ok:
    weights = await response.bytes()
    model = MoDL.from_bytes(weights)
    reference = (
        sha256(weights).hexdigest()
        == "44a3a4700107b4337485acd39ada9e6cd30761d07dd7b7a08aeabc0bef05b358"
    )
else:
    if response.status != 404:
        raise RuntimeError(f"Unable to load model weights (HTTP {response.status})")
    print("No checkpoint installed. Testing the module with random weights.")
    model = MoDL().eval().requires_grad_(False)
    reference = False
x = torch.zeros(1, 2, 32, 32)
x[0, 0, 16, 16] = 1
with torch.no_grad():
    expected = model(x)
    assert expected.shape == x.shape and expected.isfinite().all()
    if reference:
        torch.testing.assert_close(
            expected[0, 0, 16, 15:18],
            torch.tensor([-0.07535669, 0.62790644, -0.09252703]),
            atol=2e-5,
            rtol=2e-5,
        )
        assert abs(expected.square().sum().item() - 0.46682018) < 2e-5
    if torch.cuda.is_available():
        from native_kernels import stats

        model.cuda()
        image = torch.view_as_complex(x.movedim(1, -1).contiguous()).cuda()
        before = stats.readbacks
        out = model.denoise(image)
        assert stats.readbacks == before and out.device == image.device
        torch.testing.assert_close(
            torch.view_as_real(out.cpu()).movedim(-1, 1), expected, atol=2e-5, rtol=2e-5
        )
print("Torch MoDL impulse response passed")
