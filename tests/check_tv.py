"""Check the WebGPU operations used by finite differences, CG and PDHG."""

import torch
from mr2.operators import FiniteDifferenceOp
from native_kernels import stats


@torch.no_grad()
def check_tv():
    torch.manual_seed(25)
    x = torch.randn(2, 1, 7, 9, dtype=torch.complex64)
    op = FiniteDifferenceOp((-2, -1), mode="forward")
    (grad,) = op(x)
    (laplacian,) = op.H(grad)
    columns = torch.randn(2, 3, 1)
    kernel = torch.rand(14, 18)
    expected = torch.fft.ifftn(torch.fft.fftn(x, s=(14, 18)) * kernel)
    data = x.cuda()
    vectors = columns.cuda()
    before = stats.readbacks
    (g,) = op(data)
    (lap,) = op.H(g)
    norm = torch.linalg.matrix_norm(vectors, ord=2)
    fft = torch.fft.fftn(data, s=(14, 18))
    fft.mul_(kernel.cuda())
    torch.fft.ifftn(fft, out=fft)
    update = torch.lerp(data, lap, 2.0)
    thresholded = torch.relu(update.real - 0.1)
    assert before == stats.readbacks
    torch.testing.assert_close(g.cpu(), grad)
    torch.testing.assert_close(lap.cpu(), laplacian)
    torch.testing.assert_close(norm.cpu(), torch.linalg.matrix_norm(columns, ord=2))
    torch.testing.assert_close(fft.cpu(), expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(
        thresholded.cpu(), torch.relu(torch.lerp(x, laplacian, 2.0).real - 0.1)
    )
    print("WebGPU finite differences, matrix norm, in-place FFT and PDHG update passed")


check_tv()


@torch.no_grad()
def check_isclose():
    x = torch.tensor([1.0, 1.09, 1.11, torch.nan, torch.inf, -torch.inf])
    y = torch.tensor([1.0, torch.nan, torch.inf, -torch.inf])[:, None]
    left = x.repeat_interleave(2).cuda()[::2]
    right = y.cuda()
    for equal_nan in (False, True):
        options = {"rtol": 0.1, "atol": 0, "equal_nan": equal_nan}
        before = stats.readbacks
        actual = torch.isclose(left, right, **options)
        assert stats.readbacks == before
        torch.testing.assert_close(actual.cpu(), torch.isclose(x, y, **options))
    assert torch.isclose(left[0], right[0, 0]).all()
    assert not torch.isclose(left[0], left[1], rtol=0, atol=0).all()
    print("WebGPU broadcast and scalar isclose passed")


check_isclose()
