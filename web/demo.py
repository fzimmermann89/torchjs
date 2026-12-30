"""Sample a synthetic phantom in Fourier space and reconstruct it with MR2."""

import torch
import matplotlib.pyplot as plt
from mr2.operators import FastFourierOp

axis = torch.linspace(-1, 1, 192)
y, x = torch.meshgrid(axis, axis, indexing="ij")
image = ((x / 0.72) ** 2 + (y / 0.9) ** 2 < 1).float()
image -= 0.65 * ((x / 0.66) ** 2 + ((y - 0.02) / 0.83) ** 2 < 1)
image += 0.4 * (((x + 0.24) / 0.13) ** 2 + (y / 0.32) ** 2 < 1)

F = FastFourierOp(dim=(-2, -1))
(k,) = F(image)
(recon,) = F.H(k)
print("Maximum error", (recon - image).abs().max().item())

k[::2] = 0
(folded,) = F.H(k)
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, data, title in zip(
    axes, [image, recon, folded], ["Input", "Full sampling", "Every second line"]
):
    ax.imshow(data.abs().numpy(), cmap="gray")
    ax.set_title(title)
    ax.axis("off")
plt.show()
