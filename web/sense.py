"""Solve a two-coil undersampled phantom with MR2 conjugate gradients."""

import torch
import matplotlib.pyplot as plt
from mr2.operators import FastFourierOp, SensitivityOp
from mr2.algorithms.optimizers import cg

# Two coils with different sensitivity along the undersampled axis.
axis = torch.linspace(-1, 1, 96)
y, x = torch.meshgrid(axis, axis, indexing="ij")
image = ((x / 0.6) ** 2 + (y / 0.82) ** 2 < 1).float()
image -= 0.7 * ((x + 0.15) ** 2 + (y + 0.32) ** 2 < 0.06)
coils = torch.stack([1 + y, 1 - y])
S = SensitivityOp(coils[:, None])
F = FastFourierOp(dim=(-2, -1))


def encode(x):
    (k,) = F(*S(x))
    k[..., ::2, :] = 0
    return k


def adjoint(k):
    (images,) = F.H(k)
    return S.H(images)[0][0, 0]


k = encode(image)
rhs = adjoint(k)
(result,) = cg(lambda x: (adjoint(encode(x)),), rhs, max_iterations=14)
print(
    "Relative error",
    ((result - image).abs().square().sum() / image.square().sum()).sqrt().item(),
)
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, data, name in zip(axes, [image, rhs, result], ["Input", "Adjoint", "CG-SENSE"]):
    ax.imshow(data.abs().numpy(), cmap="gray")
    ax.set_title(name)
    ax.axis("off")
plt.show()
