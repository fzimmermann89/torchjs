"""Reconstruct one ISMRMRD scan with the same Walsh maps in both methods."""

import matplotlib.pyplot as plt
from mr2.algorithms.reconstruction import (
    DirectReconstruction,
    RegularizedIterativeSENSEReconstruction,
)
from mr2.data import KData
from mr2.data.traj_calculators import KTrajectoryCartesian

scan = KData.from_file("brain.h5", KTrajectoryCartesian())
direct = DirectReconstruction(scan)
sense = RegularizedIterativeSENSEReconstruction(scan, csm=direct.csm_op, n_iterations=2)
combined = direct(scan).data.squeeze()
iterative = sense(scan).data.squeeze()

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
vmax = combined.abs().max().item()
for ax, image, title in zip(axes, [combined, iterative], ["Direct", "Iterative SENSE"]):
    ax.imshow(image.abs().numpy(), cmap="gray", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()
plt.show()
