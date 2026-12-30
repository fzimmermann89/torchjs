"""Load the Cartesian demo acquisition and combine the coils by root sum of squares."""

import matplotlib.pyplot as plt
from mr2.data import KData
from mr2.data.traj_calculators import KTrajectoryCartesian
from mr2.algorithms.reconstruction import DirectReconstruction

scan = KData.from_file("brain.h5", KTrajectoryCartesian())
print("Acquired shape", tuple(scan.data.shape))
reconstruct = DirectReconstruction(scan, csm=None)
image = reconstruct(scan)
rss = image.rss().squeeze()
print("RSS mean", rss.mean().item())

plt.figure(figsize=(6, 5))
plt.imshow(rss.numpy(), cmap="gray")
plt.axis("off")
plt.title("14 coils · direct reconstruction")
plt.show()
