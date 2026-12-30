"""Generate a pixel reference with native MR2 and PyTorch."""

import os
from pathlib import Path
import runpy
import numpy as np
import matplotlib

matplotlib.use("Agg")
root = Path(__file__).resolve().parents[1]
os.chdir(root / "public")
result = runpy.run_path(str(root / "web/brain.py"))
np.save(root / "tests/reference.npy", result["rss"].numpy())
