"""Estimate coil maps and run ten conjugate gradient iterations on WebGPU."""

import matplotlib.pyplot as plt
import torch
from mr2.algorithms.reconstruction import RegularizedIterativeSENSEReconstruction
from mr2.data import KData
from mr2.data.traj_calculators import KTrajectoryCartesian

scan = KData.from_file("brain.h5", KTrajectoryCartesian())
with torch.no_grad():
    # Build the sampling operator and density weights from the CPU trajectory.
    recon = RegularizedIterativeSENSEReconstruction(
        scan, csm=None, n_iterations=10, regularization_weight=0.01
    ).cuda()
    scan.data = scan.data.cuda()
    recon.recalculate_csm(scan)
    image = recon(scan).data.cpu().squeeze()

plt.imshow(image.abs().numpy(), cmap="gray")
plt.title("WebGPU · 10 MR2 CG iterations")
plt.axis("off")
plt.show()
