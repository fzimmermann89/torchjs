"""Pack an MR2 MoDL training checkpoint for the Torch demo."""

import sys
from pathlib import Path

import torch
from torch.nn.utils.fusion import fuse_conv_bn_weights

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from modl import MoDL


def pack(state):
    """Fold evaluation-time batch normalization into each preceding convolution."""
    prefix = "network._orig_mod.module.module.module."
    cnn = {
        key.removeprefix(prefix): value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    params = []
    for i in range(0, 13, 3):
        weight, bias = cnn[f"{i}.weight"], cnn[f"{i}.bias"]
        if i < 12:
            weight, bias = fuse_conv_bn_weights(
                weight,
                bias,
                cnn[f"{i + 1}.running_mean"],
                cnn[f"{i + 1}.running_var"],
                1e-5,
                cnn[f"{i + 1}.weight"],
                cnn[f"{i + 1}.bias"],
            )
        params.extend([weight.detach(), bias.detach()])
    if [p.shape for p in params] != [p.shape for p in MoDL().parameters()]:
        raise ValueError("This demo requires MoDL channels 2, 64, 128, 128, 128, 2")
    return torch.nn.utils.parameters_to_vector(params).numpy().astype("<f4").tobytes()


if __name__ == "__main__":
    checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    data = pack(checkpoint["modl"])
    path = root / "models/modl-fastmri.f32"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    print(path)
