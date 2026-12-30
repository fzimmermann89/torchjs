"""Check complex data, batched linear algebra and MRI coil subspaces."""

import numpy as np
from mr2.algorithms.csm.espirit import espirit
from mr2.algorithms.rovir import rovir
from mr2.data import SpatialDimension
from mr2.operators import PCACompressionOp

import torch


def close(a, b):
    np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=3e-5, atol=2e-5)


torch.manual_seed(17)
x = torch.randn(2, 7, 3, dtype=torch.complex64)
u, s, vh = torch.linalg.svd(x, full_matrices=False)
close((u * s.unsqueeze(-2)) @ vh, x)
covariance = x.mH @ x
eig = torch.linalg.eigh(covariance)
close(covariance @ eig.eigenvectors, eig.eigenvectors * eig.eigenvalues.unsqueeze(-2))
L = torch.linalg.cholesky(covariance)
close(L @ L.mH, covariance)
eye = torch.eye(3, dtype=x.dtype)
inverse = torch.linalg.solve_triangular(L, eye, upper=False)
close(inverse @ L, eye.expand(2, 3, 3))
close(torch.linalg.solve(covariance, covariance), eye.expand(2, 3, 3))
close(torch.linalg.lstsq(x, x).solution, eye.expand(2, 3, 3))
close(torch.linalg.pinv(x) @ x, eye.expand(2, 3, 3))
close(torch.linalg.vecdot(x, x), x.abs().square().sum(-1).to(x.dtype))

pairs = torch.view_as_real(x)
close(torch.view_as_complex(pairs), x)
close(torch.complex(x.real, x.imag), x)
close(torch.polar(x.abs(), x.angle()), x)
close(torch.diag_embed(s).diagonal(dim1=-2, dim2=-1), s)
indices = torch.tensor([[2, 2, 1], [1, 1, 1]])
values = torch.ones(2, 3)
acc = torch.zeros(2, 3).scatter_add_(1, indices, values)
close(acc, torch.tensor([[0.0, 1.0, 2.0], [0.0, 3.0, 0.0]]))
t = torch.tensor([3.0, 1.0, 4.0, 2.0])
close(t.topk(2).values, torch.tensor([4.0, 3.0]))
close(t[t.argsort()], torch.tensor([1.0, 2.0, 3.0, 4.0]))
close(x.flatten(1).unflatten(1, (7, 3)), x)
close(x.transpose(1, 2).mT, x)
close(x.split([2, 5], 1)[1], x[:, 2:])
pca = PCACompressionOp(x, n_components=2)
(compressed,) = pca(x)
(restored,) = pca.H(compressed)
close(pca(restored)[0], compressed)

coil_images = torch.randn(4, 1, 5, 6, dtype=torch.complex64)
roi = torch.zeros(1, 5, 6, dtype=torch.bool)
roi[:, :2, :] = True
op = rovir(coil_images, roi, n_compressed_coils=2)
(signal,) = op(coil_images)
close(op(*op.H(signal))[0], signal)
close(torch.linalg.solve_ex(covariance, covariance).result, eye.expand(2, 3, 3))
close(torch.linalg.solve_ex(torch.zeros(2, 2), torch.ones(2)).info, torch.tensor(1))
close(torch.arange(5).unfold(0, 3, 2), torch.tensor([[0, 1, 2], [2, 3, 4]]))
close(
    torch.tensor([1, 4, 0]).scatter_reduce_(
        0, torch.tensor([0, 2, 2]), torch.tensor([3, 5, 4]), reduce="amax"
    ),
    torch.tensor([3, 4, 5]),
)
close(
    torch.bucketize(torch.tensor([3.0, 1.0, 0.0]), torch.tensor([1.0, 2.0, 3.0])),
    torch.tensor([2, 0, 0]),
)
# Two coils with equal amplitude and 90 degrees relative phase.
base = torch.randn(1, 7, 8, dtype=torch.complex64)
maps = espirit(
    torch.stack((base, 1j * base)), SpatialDimension(1, 8, 8), kernel_width=3
)
close(maps[0].abs(), torch.ones(1, 8, 8) / 2**0.5)
close(maps[1], 1j * maps[0])
print("Complex tensor, linear algebra, PCA, ROVir and ESPIRiT checks passed")

from torch.utils.data import DataLoader, TensorDataset
from mr2.phantoms.ismrmrd import IsmrmrdDataset

dataset = IsmrmrdDataset("brain.h5")
assert len(dataset) == 1
scan = next(iter(DataLoader(dataset, batch_size=None)))
assert scan.data.shape == (1, 14, 1, 100, 232)
batches = list(DataLoader(TensorDataset(torch.arange(5)), batch_size=2))
assert [batch[0].tolist() for batch in batches] == [[0, 1], [2, 3], [4]]

# The Wasm wheel omits the BLAS triangular solve. Check orientation and gradients.
a = torch.tensor([[2.0, 3.0], [7.0, 4.0]], requires_grad=True)
b = torch.tensor([[1.0, 5.0]])
sol = torch.linalg.solve_triangular(a, b, upper=True, left=False, unitriangular=True)
torch.testing.assert_close(sol, torch.tensor([[1.0, 2.0]]))
sol.sum().backward()
torch.testing.assert_close(a.grad, torch.tensor([[0.0, -1.0], [0.0, 0.0]]))

# Reusing the XML schema must leave document values and nested objects independent.
import h5py
from ismrmrd.xsd import CreateFromDocument

with h5py.File("brain.h5", "r") as f:
    xml = f[next(iter(f))]["xml"][0]
first = CreateFromDocument(xml)
size = first.encoding[0].encodedSpace.matrixSize
original = size.x
size.x = 0
assert CreateFromDocument(xml.decode()).encoding[0].encodedSpace.matrixSize.x == original
