"""Check NUFFT derivatives against an explicit centered Fourier matrix."""

import torch
from pytorch_finufft.functional import finufft_type1, finufft_type2


def check_nufft_grad(device):
    def close(actual, expected):
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-4, atol=2e-4)

    torch.manual_seed(12)
    host = torch.tensor([[[-2.1, -0.5, 0.1, 0.8]], [[-1.0, -0.1, 0.7, 2.4]]])
    matrix = torch.exp(-1j * host.transpose(1, 2) * torch.arange(-4, 4))
    x = torch.randn(2, 3, 8, dtype=torch.complex64)
    g = torch.randn(2, 3, 4, dtype=torch.complex64)
    points, cotangent = host.to(device), g.to(device)

    leaf = x.to(device).requires_grad_()
    y = torch.vmap(finufft_type2)(points, leaf.conj())
    close(y.detach(), x.conj() @ matrix.mT)
    (dx,) = torch.autograd.grad(y, leaf, cotangent)
    close(dx, (g @ matrix.conj()).conj())

    leaf = cotangent.clone().requires_grad_()
    image = torch.vmap(lambda p, v: finufft_type1(p, v, (8,)))(points, leaf)
    close(image.detach(), g @ matrix.conj())
    (dg,) = torch.autograd.grad(image, leaf, x.to(device))
    close(dg, x @ matrix.mT)

    # One input for every trajectory accumulates its gradient over the batch.
    leaf = x[0].to(device).requires_grad_()
    y = torch.vmap(finufft_type2, in_dims=(0, None))(points, leaf)
    (dx,) = torch.autograd.grad(y, leaf, cotangent)
    close(dx, (g @ matrix.conj()).sum(0))

    shared = torch.vmap(lambda v: finufft_type1(points[0], v, (8,)))(cotangent)
    close(shared, g @ matrix[0].conj())
    # The outer batch shares the trajectories of the inner one.
    batch = torch.stack([x, 2 * x, x.flip(0)])
    nested = torch.vmap(torch.vmap(finufft_type2), in_dims=(None, 0))(
        points, batch.to(device)
    )
    close(nested, batch @ matrix.mT)

    _, tangent = torch.func.jvp(
        lambda v: finufft_type2(points[0], v), (x[0].to(device),), (x[1].to(device),)
    )
    close(tangent, x[1] @ matrix[0].T)
    print("Batched NUFFT and derivatives passed on", points.device)


check_nufft_grad("cpu")
if torch.cuda.is_available():
    check_nufft_grad("cuda")
