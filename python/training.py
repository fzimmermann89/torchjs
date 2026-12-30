"""ATen training operations composed from WebGPU tensor operations."""

from functools import partial

import torch


def _sigmoid(x):
    return ((-x).exp() + 1).reciprocal()


def _silu_backward(grad, x):
    s = _sigmoid(x)
    return grad * s * (1 + x * (1 - s))


def _normalized(x, axes, eps):
    mean = x.mean(axes, True)
    centered = x - mean
    rstd = (centered.square().mean(axes, True) + eps).sqrt().reciprocal()
    return centered * rstd, mean, rstd


def _normalized_backward(g, z, axes, rstd):
    # Remove the constant and normalized-input components in each group.
    return (g - g.mean(axes, True) - z * (z * g).mean(axes, True)) * rstd


def _layer_norm(x, normalized_shape, weight, bias, eps):
    shape = tuple(normalized_shape)
    if not shape or x.shape[-len(shape) :] != shape:
        raise RuntimeError("normalized_shape must match the trailing dimensions")
    if any(p is not None and p.shape != shape for p in (weight, bias)):
        raise RuntimeError("Layer norm parameters must match normalized_shape")
    axes = tuple(range(-len(shape), 0))
    y, mean, rstd = _normalized(x, axes, eps)
    if weight is not None:
        y = y * weight
    if bias is not None:
        y = y + bias
    return y, mean, rstd


def _layer_norm_backward(grad, x, normalized_shape, mean, rstd, weight, bias, mask):
    axes = tuple(range(-len(normalized_shape), 0))
    batch = tuple(range(x.ndim - len(normalized_shape)))
    dx = dw = db = None
    if mask[0] or mask[1]:
        z = (x - mean) * rstd
        if mask[0]:
            g = grad if weight is None else grad * weight
            dx = _normalized_backward(g, z, axes, rstd)
        if mask[1]:
            dw = (grad * z).sum(batch) if batch else grad * z
    if mask[2]:
        db = grad.sum(batch) if batch else grad.clone()
    return dx, dw, db


def _softmax(x, dim, half_to_float, *, log=False):
    if half_to_float:
        x = x.float()
    if not x.numel():
        return x.clone()
    if x.ndim == 0:
        return _softmax(x.view(1), dim, False, log=log).reshape(())
    shifted = x - x.amax(dim, True)
    weights = shifted.exp()
    total = weights.sum(dim, True)
    return shifted - total.log() if log else weights / total


def _safe_softmax(x, dim, dtype=None):
    if dtype is not None:
        x = x.to(dtype)
    y = torch.softmax(x, dim)
    masked = (x == -torch.inf).all(dim, True)
    return torch.where(masked, torch.zeros_like(y), y)


def _softmax_backward(grad, y, dim, input_dtype, *, log=False):
    if not y.numel():
        return grad.to(input_dtype)
    if not y.ndim:
        return _softmax_backward(
            grad.view(1), y.view(1), dim, input_dtype, log=log
        ).reshape(())
    if log:
        dx = grad - y.exp() * grad.sum(dim, True)
    else:
        dx = y * (grad - (grad * y).sum(dim, True))
    return dx.to(input_dtype)


def _tanh(x):
    e = (-2 * x.abs()).exp()
    return x.sgn() * ((1 - e) / (1 + e))


def _gelu_gate(x, approximate):
    if approximate == "tanh":
        return _sigmoid(1.5957691216 * x * (1 + 0.044715 * x.square()))
    if approximate != "none":
        raise RuntimeError("approximate must be 'none' or 'tanh'")
    # Abramowitz and Stegun 26.2.17. Compute the normal tail directly
    # to avoid cancellation for negative inputs.
    t = (1 + 0.2316419 * x.abs()).reciprocal()
    poly = 1.330274429 * t - 1.821255978
    poly = ((poly * t + 1.781477937) * t - 0.356563782) * t + 0.319381530
    tail = poly * t * _normal_density(x)
    return torch.where(x < 0, tail, 1 - tail)


def _normal_density(x):
    return 0.3989422804 * (-0.5 * x.square()).exp()


def _gelu(x, *, approximate="none"):
    return x * _gelu_gate(x, approximate)


def _gelu_backward(grad, x, *, approximate="none"):
    gate = _gelu_gate(x, approximate)
    if approximate == "tanh":
        derivative = gate * (1 - gate) * 1.5957691216 * (1 + 3 * 0.044715 * x.square())
    else:
        derivative = _normal_density(x)
    return grad * (gate + x * derivative)


def _leaky_relu(x, negative_slope=0.01):
    return torch.where(x > 0, x, x * negative_slope)


def _leaky_relu_backward(grad, x, negative_slope, self_is_result):
    if self_is_result and negative_slope < 0:
        raise RuntimeError("In-place leaky ReLU backward requires a nonnegative slope")
    return torch.where(x > 0, grad, grad * negative_slope)


def _channels(x):
    return (1, x.shape[1]) + (1,) * (x.ndim - 2)


def _group_norm(x, weight, bias, n, c, spatial, groups, eps):
    grouped = x.reshape(n, groups, c // groups * spatial)
    normalized, mean, rstd = _normalized(grouped, -1, eps)
    y = normalized.reshape_as(x)
    if weight is not None:
        y = y * weight.view(_channels(x))
    if bias is not None:
        y = y + bias.view(_channels(x))
    return y, mean.squeeze(-1), rstd.squeeze(-1)


def _group_norm_backward(grad, x, mean, rstd, weight, n, c, spatial, groups, mask):
    shape = (n, groups, c // groups * spatial)
    axes = (0, *range(2, x.ndim))
    z = (x.reshape(shape) - mean.unsqueeze(-1)) * rstd.unsqueeze(-1)
    dx = None
    if mask[0]:
        g = grad if weight is None else grad * weight.view(_channels(x))
        g = g.reshape(shape)
        dx = _normalized_backward(g, z, -1, rstd.unsqueeze(-1)).reshape_as(x)
    dw = (grad * z.reshape_as(x)).sum(axes) if mask[1] else None
    db = grad.sum(axes) if mask[2] else None
    return dx, dw, db


def _batch_norm(x, weight, bias, running_mean, running_var, training, momentum, eps):
    shape = _channels(x)
    axes = (0, *range(2, x.ndim))
    if training:
        mean = x.mean(axes)
        centered = x - mean.view(shape)
        var = centered.square().mean(axes)
        invstd = (var + eps).sqrt().reciprocal()
        if running_mean is not None:
            running_mean.lerp_(mean, momentum)
        if running_var is not None:
            count = x.numel() // x.shape[1]
            running_var.lerp_(
                var * (count / (count - 1) if count > 1 else float("nan")), momentum
            )
        saved = (mean, invstd)
    else:
        if running_mean is None or running_var is None:
            raise RuntimeError("Batch norm evaluation requires running statistics")
        centered = x - running_mean.view(shape)
        invstd = (running_var + eps).sqrt().reciprocal()
        saved = (x.new_empty(0), x.new_empty(0))
    y = centered * invstd.view(shape)
    if weight is not None:
        y = y * weight.view(shape)
    if bias is not None:
        y = y + bias.view(shape)
    return y, *saved


def _batch_norm_backward(
    grad, x, weight, running_mean, running_var, mean, invstd, train, eps, mask
):
    shape = _channels(x)
    axes = (0, *range(2, x.ndim))
    if not train:
        mean = running_mean
        invstd = (running_var + eps).sqrt().reciprocal()
    rstd = invstd.view(shape)
    z = (x - mean.view(shape)) * rstd
    dx = None
    if mask[0]:
        g = grad if weight is None else grad * weight.view(shape)
        dx = _normalized_backward(g, z, axes, rstd) if train else g * rstd
    return (
        dx,
        (grad * z).sum(axes) if mask[1] else None,
        grad.sum(axes) if mask[2] else None,
    )


def _like(
    x,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    memory_format=torch.preserve_format,
):
    if layout not in (None, torch.strided) or pin_memory:
        raise RuntimeError("Expected unpinned strided storage")
    return torch.empty_like(x, dtype=dtype, device=device, memory_format=memory_format)


def _addmm(x, a, b, *, beta=1, alpha=1):
    product = torch.mm(a, b) * alpha
    return product if beta == 0 else product + x * beta


def _addcmul(x, a, b, *, value=1):
    return x + (a * b) * value


def _addcdiv(x, a, b, *, value=1):
    return x + (a / b) * value


def _inplace(op):
    def apply(x, *args, **kwargs):
        return x.copy_(op(x, *args, **kwargs))

    return apply


def install(ops):
    ops.impl("native_layer_norm", _layer_norm)
    ops.impl("native_layer_norm_backward", _layer_norm_backward)
    ops.impl("_softmax", _softmax)
    ops.impl("_safe_softmax", _safe_softmax)
    ops.impl("_softmax_backward_data", _softmax_backward)
    ops.impl("_log_softmax", partial(_softmax, log=True))
    ops.impl("_log_softmax_backward_data", partial(_softmax_backward, log=True))
    ops.impl("gelu", _gelu)
    ops.impl("gelu_backward", _gelu_backward)
    ops.impl("leaky_relu", _leaky_relu)
    ops.impl("leaky_relu_", _inplace(_leaky_relu))
    ops.impl("leaky_relu_backward", _leaky_relu_backward)
    ops.impl("tanh", _tanh)
    ops.impl("tanh_backward", lambda grad, y: grad * (1 - y.square()))
    ops.impl("relu_", _inplace(torch.relu))
    ops.impl("silu_", _inplace(torch.nn.functional.silu))
    ops.impl("floor_", _inplace(torch.floor))
    ops.impl("sigmoid", _sigmoid)
    ops.impl("sigmoid_backward", lambda grad, y: grad * y * (1 - y))
    ops.impl("silu", lambda x: x * _sigmoid(x))
    ops.impl("silu_backward", _silu_backward)
    ops.impl(
        "threshold_backward",
        lambda grad, x, t: torch.where(x <= t, torch.zeros_like(grad), grad),
    )
    ops.impl("native_batch_norm", _batch_norm)
    ops.impl("native_batch_norm_backward", _batch_norm_backward)
    ops.impl("native_group_norm", _group_norm)
    ops.impl("native_group_norm_backward", _group_norm_backward)
    ops.impl("zeros_like", lambda x, **kw: _like(x, **kw).zero_())
    ops.impl("ones_like", lambda x, **kw: _like(x, **kw).fill_(1))
    ops.impl("full_like", lambda x, value, **kw: _like(x, **kw).fill_(value))
    ops.impl("addmm", _addmm)
    ops.impl("addcmul", _addcmul)
    ops.impl("addcdiv", _addcdiv)
    ops.impl("addcmul_", _inplace(_addcmul))
    ops.impl("addcdiv_", _inplace(_addcdiv))
    ops.impl("lerp_.Scalar", _inplace(torch.lerp))
    ops.impl("rsqrt", lambda x: x.sqrt().reciprocal())
