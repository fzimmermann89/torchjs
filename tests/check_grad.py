"""First-order gradient and optimizer checks, also executable in native PyTorch."""

import numpy as np

import torch


def assert_close(x, y):
    np.testing.assert_allclose(x.detach().numpy(), np.asarray(y), rtol=2e-5, atol=2e-5)


x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
y = (x * b + 2).square().mean()
dx, db = torch.autograd.grad(y, (x, b), retain_graph=True)
assert_close(dx, [2.5 / 3, 1, 3.5 / 3])
assert_close(db, 2 * (2.5 + 6 + 10.5) / 3)
assert x.grad is None
y.backward()
assert_close(x.grad, dx)
x[torch.tensor([0, 0, 2])].sum().backward()
assert_close(x.grad, dx + torch.tensor([2.0, 0.0, 1.0]))
with torch.no_grad():
    assert not (x * x).requires_grad

a = torch.tensor([[2.0, -3.0], [0.2, 0.1]], requires_grad=True)
p = torch.tensor([2.0, 1.0], requires_grad=True)
(a @ p).sum().backward()
assert_close(a.grad, [[2.0, 1.0], [2.0, 1.0]])
assert_close(p.grad, [2.2, -2.9])

z = torch.tensor([1 + 2j, 3 - 4j, -1j], requires_grad=True)
spectrum = torch.fft.fftn(z, norm="ortho")
loss = spectrum.abs().square().sum()
loss.backward()
assert_close(z.grad, 2 * z.detach())
(d,) = torch.autograd.grad((z.conj() * z).real.sum(), (z,))
assert_close(d, 2 * z.detach())


class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, g):
        return 2 * g * ctx.saved_tensors[0]


q = torch.tensor(3.0, requires_grad=True)
Square.apply(q).backward()
assert_close(q.grad, 6.0)

for opt, expected in [
    (torch.optim.SGD, 1.8),
    (torch.optim.Adam, 1.9),
    (torch.optim.AdamW, 1.898),
]:
    w = torch.tensor(2.0, requires_grad=True)
    optimizer = opt([w], lr=0.1)
    (w - 1).square().backward()
    optimizer.step()
    assert_close(w, expected)
    optimizer.zero_grad(set_to_none=True)
    assert w.grad is None

from mr2.algorithms.optimizers import adam
from mr2.data.traj_calculators import KTrajectoryRadial2D
from mr2.operators import NonUniformFastFourierOp

(result,) = adam(
    lambda x: ((x - 1).square().sum(),),
    (torch.tensor([2.0]),),
    max_iterations=1,
    learning_rate=0.1,
    weight_decay=0.01,
    decoupled_weight_decay=True,
)
assert_close(result, [1.898])

traj = KTrajectoryRadial2D()(
    n_k0=12, k0_center=6, k1_idx=torch.arange(10).float()[:, None]
)
operator = NonUniformFastFourierOp(("y", "x"), (12, 12), (12, 12), traj)
image = torch.randn(1, 1, 1, 12, 12, dtype=torch.complex64).requires_grad_()
(samples,) = operator(image)
samples.abs().square().sum().backward()
(expected,) = operator.H(2 * samples.detach())
assert_close(image.grad, expected)
t = torch.tensor([3.0, 4.0], requires_grad=True)
torch.linalg.vector_norm(t).backward()
assert_close(t.grad, [0.6, 0.8])
z = torch.tensor([1 + 2j, 3 + 4j], requires_grad=True)
torch.view_as_real(z).square().sum().backward()
assert_close(z.grad, 2 * z.detach())
print("Autograd and optimizer checks passed")

grad = torch.func.grad(lambda t: t.square().sum())
assert_close(grad(torch.tensor([2.0, -3.0])), [4.0, -6.0])
_, pullback = torch.func.vjp(lambda t: t.exp(), torch.tensor([0.0, 0.0]))
assert_close(pullback(torch.tensor([1.0, 2.0]))[0], [1.0, 2.0])

from mr2.operators import DownSamplingOp, FastFourierOp

for op in [
    DownSamplingOp((-2, -1), (7, 8), (3, 5)),
    FastFourierOp((-2, -1), (7, 8), (10, 9)),
]:
    a = torch.randn(2, 7, 8, dtype=torch.complex64, requires_grad=True)
    (b,) = op(a)
    b.abs().square().sum().backward()
    assert_close(a.grad, op.H(2 * b.detach())[0].detach().numpy())

from mr2.algorithms.optimizers import lbfgs

for search in (None, "strong_wolfe"):
    (fitted,) = lbfgs(
        lambda x: ((x - 2).abs().square().sum(),),
        (torch.tensor([1 + 2j, 4 + 1j]),),
        line_search_fn=search,
        max_iterations=12,
    )
    assert_close(fitted, [2, 2])
x = torch.randn(4, 6, dtype=torch.complex64, requires_grad=True)
torch.fft.fftn(x, s=(7, 4), norm="ortho").abs().square().sum().backward()
expected = 2 * x.detach().numpy()
expected[:, 4:] = 0
assert_close(x.grad, expected)
