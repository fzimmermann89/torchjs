"""Periodic gridding without Fourier transforms for MR2 Pipe compensation."""

import math
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _window():
    from scipy.special import pro_ang1

    # Order-zero prolate spheroidal kernel, tabulated once for linear interpolation.
    radius = np.linspace(0, 1, 2049)
    weights, _ = pro_ang1(0, 0, np.pi * 7 * 0.75 - 0.05, np.minimum(radius, 1 - 1e-10))
    return radius, weights / weights[0]


@lru_cache(maxsize=1)
def _plan(shape, positions):
    from scipy.sparse import csr_matrix

    points = np.frombuffer(positions, np.float64).reshape(len(shape), -1)
    count = points.shape[1]
    if count * 7 ** len(shape) > 2**24:
        raise MemoryError("Spread-only interpolation plan exceeds 16 million taps")
    cells = np.zeros((count, 1), np.int32)
    # Accumulate in double precision on the host. Otherwise uniform Pipe
    # weights can drift past MR2’s tolerance for repeated dimensions.
    weights = np.ones((count, 1), np.float64)
    for n, axis in zip(shape, points):
        u = (axis / (2 * np.pi) + 0.5) % 1 * n
        first = np.ceil(u - 3.5).astype(np.int32)
        grid = first[:, None] + np.arange(7, dtype=np.int32)
        tap = np.interp(np.abs(grid - u[:, None]) / 3.5, *_window())
        cells = (cells[:, :, None] * n + (grid % n)[:, None, :]).reshape(count, -1)
        weights = (weights[:, :, None] * tap[:, None, :]).reshape(count, -1)
    indptr = np.arange(count + 1, dtype=np.int32) * cells.shape[1]
    return csr_matrix(
        (weights.ravel(), cells.ravel(), indptr), shape=(count, math.prod(shape))
    )


def spread(coords, data, shape, adjoint):
    plan = _plan(shape, coords.tobytes())
    matrix = plan.T if adjoint else plan
    vectors = data.reshape(-1, matrix.shape[1]).T
    # SciPy promotes every sparse coefficient to complex for complex inputs.
    # A real-valued signal needs only one real sparse product.
    if not vectors.imag.any():
        return (matrix @ vectors.real).T.astype(data.dtype)
    return (matrix @ vectors).T.astype(data.dtype, copy=False)


@lru_cache(maxsize=1)
def _gpu_plan(shape, positions, device):
    import torch

    def buffers(matrix):
        return tuple(
            torch.from_numpy(array).to(device)
            for array in (matrix.indptr, matrix.indices, matrix.data)
        )

    plan = _plan(shape, positions).astype(np.float32)
    return buffers(plan), buffers(plan.T.tocsr())


def spread_gpu(coords, values, shape, adjoint, key):
    """Apply a fixed gridding plan to complex64 batches in WebGPU storage."""
    import native_kernels
    import torch

    rows, columns, weights = _gpu_plan(shape, key, values.device)[adjoint]
    batch = values.shape[:-1] if adjoint else values.shape[: -len(shape)]
    target = shape if adjoint else (coords.shape[-1],)
    data = values.resolve_conj().resolve_neg().contiguous()
    output = torch.empty((*batch, *target), device=data.device, dtype=data.dtype)
    handle = torch.ops.webgpu.buffer_id
    native_kernels.spread(
        handle(data),
        data.storage_offset(),
        data.numel(),
        handle(output),
        tuple(output.shape),
        handle(rows),
        rows.numel(),
        handle(columns),
        columns.numel(),
        handle(weights),
    )
    return output
