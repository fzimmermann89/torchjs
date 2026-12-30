"""Apply the MR2 nonuniform Fourier operator to a radial trajectory."""

import torch
import matplotlib.pyplot as plt
from mr2.data.traj_calculators import KTrajectoryRadial2D
from mr2.operators import NonUniformFastFourierOp

n = 192
spokes = 128
traj = KTrajectoryRadial2D()(
    n_k0=n, k0_center=n // 2, k1_idx=torch.arange(spokes).float()[:, None]
)
F = NonUniformFastFourierOp(("y", "x"), (n, n), (n, n), traj)
axis = torch.linspace(-1, 1, n)
y, x = torch.meshgrid(axis, axis, indexing="ij")
phantom = ((x / 0.75) ** 2 + (y / 0.9) ** 2 < 1).float()
phantom -= 0.6 * ((x + 0.2) ** 2 + (y - 0.1) ** 2 < 0.08)
image = phantom.to(torch.complex64)[None, None, None]
(samples,) = F(image)
from mr2.algorithms.dcf.dcf_pipe import dcf_pipe

weights = dcf_pipe(torch.cat([traj.ky, traj.kx], dim=-4), (n, n), n_iterations=6)
(recon,) = F.H(samples * weights.unsqueeze(-4))
print("Radial samples", tuple(samples.shape))
fig, axes = plt.subplots(1, 2, figsize=(7, 4))
for ax, data, title in zip(axes, [image, recon], ["Original", "Radial adjoint"]):
    ax.imshow(data.abs().squeeze().numpy(), cmap="gray")
    ax.set_title(title)
    ax.axis("off")
plt.show()
