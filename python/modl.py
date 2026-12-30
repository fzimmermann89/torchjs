"""MoDL inference with batch normalization folded into the five convolutions."""

import itertools

import torch
from torch import nn


class MoDL(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (2, 64, 128, 128, 128, 2)
        layers = []
        for i, (n_in, n_out) in enumerate(itertools.pairwise(channels)):
            if i:
                layers.append(nn.ReLU())
            layers.append(nn.Conv2d(n_in, n_out, 3, padding=1))
        self.cnn = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.cnn(x)

    def denoise(self, image):
        planes = torch.view_as_real(image.resolve_conj()).reshape(
            -1, *image.shape[-2:], 2
        )
        out = self(planes.movedim(-1, 1)).movedim(1, -1).contiguous()
        return torch.view_as_complex(out).reshape_as(image)

    @classmethod
    def from_bytes(cls, data):
        # Each convolution stores OIHW
        # weights followed by bias, as little-endian float32, in module order.
        flat = torch.frombuffer(bytearray(data), dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            model = cls().eval().requires_grad_(False)
        if flat.numel() != sum(p.numel() for p in model.parameters()):
            raise ValueError("Unexpected MoDL checkpoint length")
        torch.nn.utils.vector_to_parameters(flat, model.parameters())
        return model
