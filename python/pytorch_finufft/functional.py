"""Centered type 1/2 transforms with a shared Wasm or WebGPU gridding plan."""

import math
import weakref

import numpy as np
import torch

from .spread import spread, spread_gpu

_kernel = None
_calls = 0
_geometries = []


def _coordinates(points):
    """Copy a trajectory to the host, reusing unchanged WebGPU coordinates.

    Returns the positions and the bytes that identify them in plan caches.
    """
    # CPU memory may change without a version bump, for example through NumPy.
    cacheable = points.device.type == "webgpu" and not points.is_inference()
    if cacheable:
        # Fresh views of one trajectory share their base and its version.
        base = points if points._base is None else points._base
        layout = (
            torch.ops.webgpu.buffer_id(points),
            points._version,
            points.shape,
            points.stride(),
            points.storage_offset(),
            points.dtype,
            points.is_neg(),
        )
        _geometries[:] = [entry for entry in _geometries if entry[0]() is not None]
        for i, (ref, previous, coords, key) in enumerate(_geometries):
            if ref() is base and previous == layout:
                _geometries.insert(0, _geometries.pop(i))
                return coords, key
    key = points.cpu().numpy(force=True).astype(np.float64).tobytes()
    coords = np.frombuffer(key, np.float64).reshape(points.shape)
    if not np.isfinite(coords).all():
        raise ValueError("Invalid sample positions")
    if cacheable:
        # Two entries, as in the plan cache of the native kernels.
        _geometries[:] = [(weakref.ref(base), layout, coords, key), *_geometries[:1]]
    return coords, key


def _is_native(values):
    return values.device.type == "webgpu" and values.dtype == torch.complex64


def _spread_only(options):
    return options.get("spreadinterponly") or options.get("gpu_spreadinterponly")


def _native(coords, values, shape, target, adjoint):
    """Transform complex64 WebGPU storage. Only the geometry is on the host."""
    import native_kernels

    data = values.resolve_conj().resolve_neg().contiguous()
    if data.storage_offset():
        data = data.clone()
    output = torch.empty(target, dtype=data.dtype, device=data.device)
    native_kernels.nufft(
        torch.ops.webgpu.buffer_id(data),
        torch.ops.webgpu.buffer_id(output),
        tuple(data.shape),
        coords.ravel(),
        shape,
        adjoint,
        len(coords) if coords.ndim == 3 else 1,
    )
    return output


def _transform(points, values, shape, adjoint, isign, modeord, options):
    """Apply one trajectory, or a leading batch of them on WebGPU."""
    shape = tuple(map(int, shape))
    if modeord != 0:
        raise NotImplementedError("Only centered Fourier sums are available")
    if points.ndim not in (2, 3) or not 1 <= len(shape) == points.size(-2) <= 3:
        raise ValueError("Expected points of shape (dimensions, samples)")
    if points.requires_grad:
        raise NotImplementedError("Trajectory gradients are unavailable")
    coords, key = _coordinates(points)
    if isign not in (-1, 1) or min(shape) <= 0:
        raise ValueError("Invalid sign or shape")
    samples = points.size(-1)
    src, dst = ((samples,), shape) if adjoint else (shape, (samples,))
    if values.shape[-len(src) :] != src:
        raise ValueError("Input and trajectory shapes do not match")
    batch = values.shape[: -len(src)]
    joint = math.prod(batch)
    if not values.is_complex():
        raise TypeError("Expected complex values")
    if not samples or not joint:
        return values.new_zeros((*batch, *dst))
    if _spread_only(options):
        if _is_native(values):
            return spread_gpu(coords, values, shape, adjoint, key)
        array = spread(coords, values.cpu().numpy(force=True), shape, adjoint)
    elif _kernel is not None and values.dtype == torch.complex64:
        oversampling = float(options.get("upsampfac", 2) or 2)
        if oversampling not in (1.25, 2):
            raise ValueError("Supported oversampling factors are 1.25 and 2")
        if isign != (1 if adjoint else -1):
            coords = -coords
        if _is_native(values):
            return _native(coords, values, shape, (*batch, *dst), adjoint)
        buffer = np.ascontiguousarray(values.numpy(force=True)).view(np.float32).ravel()
        array = np.empty((*batch, *dst), dtype=np.complex64)
        result = _kernel(
            buffer,
            array.view(np.float32).ravel(),
            coords.ravel(),
            shape,
            joint,
            adjoint,
            oversampling,
        )
        if hasattr(result, "then"):
            from pyodide.ffi import run_sync

            run_sync(result)
        global _calls
        _calls += 1
    else:
        # Keep a bounded, double precision reference for small problems.
        if math.prod(shape) * samples > 2**22:
            raise NotImplementedError(
                "Large transforms require the browser complex64 backend"
            )
        data = values.cpu().numpy(force=True)
        modes = (
            np.indices(shape).reshape(len(shape), -1) - np.array(shape)[:, None] // 2
        )
        matrix = np.exp(1j * isign * (coords.T @ modes))
        array = data.reshape(joint, -1) @ (matrix if adjoint else matrix.T).astype(
            data.dtype
        )
    return torch.from_numpy(array.reshape(*batch, *dst)).to(values.device)


class _NUFFT(torch.autograd.Function):
    """Expose the linear transform and its adjoint to PyTorch and torch.func."""

    @staticmethod
    def forward(points, values, shape, adjoint, isign, modeord, options):
        return _transform(points, values, shape, adjoint, isign, modeord, options)

    @staticmethod
    def setup_context(ctx, inputs, output):
        points, _, shape, adjoint, isign, modeord, options = inputs
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(points)
        ctx.save_for_forward(points)
        ctx.args = (tuple(shape), adjoint, isign, modeord, options)

    @staticmethod
    def backward(ctx, grad):
        (points,) = ctx.saved_tensors
        shape, adjoint, isign, modeord, options = ctx.args
        dx = _NUFFT.apply(points, grad, shape, not adjoint, -isign, modeord, options)
        return None, dx, None, None, None, None, None

    @staticmethod
    def jvp(ctx, dpoints, dvalues, *unused):
        if dpoints is not None:
            raise NotImplementedError("Trajectory gradients are unavailable")
        (points,) = ctx.saved_tensors
        return _NUFFT.apply(points, dvalues, *ctx.args)

    @staticmethod
    def vmap(info, in_dims, points, values, *args):
        # Coils sharing one geometry can use a single gridding plan. A batch of
        # trajectories keeps its own axis first.
        p_dim, v_dim = in_dims[:2]
        if p_dim is None:
            axis = points.ndim - 2
            return _NUFFT.apply(points, values.movedim(v_dim, axis), *args), axis
        # Separate trajectories also form a single WebGPU plan.
        if points.ndim == 3 and _is_native(values) and not _spread_only(args[-1]):
            data = (
                values.expand(info.batch_size, *values.shape)
                if v_dim is None
                else values.movedim(v_dim, 0)
            )
            return _NUFFT.apply(points.movedim(p_dim, 0), data, *args), 0
        outputs = [
            _NUFFT.apply(
                points.select(p_dim, i),
                values if v_dim is None else values.select(v_dim, i),
                *args,
            )
            for i in range(info.batch_size)
        ]
        return torch.stack(outputs), 0


def _check(points):
    if points.ndim != 2:
        raise ValueError("Expected points of shape (dimensions, samples)")


def finufft_type2(points, values, *, isign=-1, modeord=0, **options):
    _check(points)
    shape = values.shape[-len(points) :]
    return _NUFFT.apply(points, values, shape, False, isign, modeord, options)


def finufft_type1(points, values, output_shape, *, isign=1, modeord=0, **options):
    _check(points)
    return _NUFFT.apply(points, values, output_shape, True, isign, modeord, options)
