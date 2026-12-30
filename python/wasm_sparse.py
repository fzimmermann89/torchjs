"""Two-dimensional sparse matrices whose dense size exceeds Wasm32 limits."""

import math

import torch

_native_coo = torch.sparse_coo_tensor


class LargeSparse(torch.Tensor):
    """Report logical sizes via ATen and store only SciPy COO or CSR data."""

    @staticmethod
    def __new__(cls, matrix):
        values = torch.from_numpy(matrix.data)
        # Native TensorImpl computes the dense storage size even for sparse
        # layouts. Keep its allocation bounded and dispatch sizes separately.
        self = torch.Tensor._make_wrapper_subclass(
            cls,
            (matrix.nnz,),
            dtype=values.dtype,
            device="cpu",
            dispatch_sizes_strides_policy="sizes",
        )
        self.matrix = matrix
        return self

    @property
    def layout(self):
        return torch.sparse_coo if self.matrix.format == "coo" else torch.sparse_csr

    def coalesce(self):
        if self.matrix.has_canonical_format:
            return self
        result = self.matrix.copy()
        result.sum_duplicates()
        return LargeSparse(result)

    def is_coalesced(self):
        return self.matrix.has_canonical_format

    def indices(self):
        if not self.is_coalesced():
            raise RuntimeError("Coalesce sparse tensor before reading indices")
        return torch.stack([torch.from_numpy(a).long() for a in self.matrix.coords])

    def values(self):
        if not self.is_coalesced():
            raise RuntimeError("Coalesce sparse tensor before reading values")
        return torch.from_numpy(self.matrix.data)

    def to_sparse_csr(self):
        return LargeSparse(self.matrix.tocsr())

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        x = args[0]
        matrix = x.matrix
        name = func.__name__
        if name == "sym_size.default":
            return matrix.shape
        if name == "sym_numel.default":
            return math.prod(matrix.shape)
        if name == "dim.default":
            return 2
        if name in ("detach.default", "alias.default"):
            return cls(matrix)
        if name == "clone.default":
            return cls(matrix.copy())
        if name in ("transpose.int", "t.default"):
            if name == "transpose.int" and args[1] % 2 == args[2] % 2:
                return cls(matrix)
            return cls(matrix.transpose().tocoo())
        if name in ("mv.default", "mm.default"):
            return torch.from_numpy(matrix @ args[1].detach().numpy(force=True))
        if name == "sum.dim_IntList" and len(args[1]) == 1:
            axis = args[1][0] % 2
            total = torch.from_numpy(matrix.sum(axis=axis).A)
            return total if len(args) > 2 and args[2] else total.squeeze(axis)
        if name == "mul_.Tensor":
            # Scale only stored entries, including for a broadcast row/column.
            scale = args[1].numpy(force=True)
            if scale.ndim > 2:
                raise RuntimeError("Expected a scalar, vector or matrix")
            scale = scale.reshape((1,) * (2 - scale.ndim) + scale.shape)
            if any(
                n not in (1, m) for n, m in zip(scale.shape, matrix.shape, strict=True)
            ):
                raise RuntimeError("Incompatible sparse broadcast")
            matrix.data *= scale[
                matrix.row if scale.shape[0] > 1 else 0,
                matrix.col if scale.shape[1] > 1 else 0,
            ]
            return x
        raise NotImplementedError(f"Large sparse Wasm matrices do not implement {func}")


def sparse_coo_tensor(*args, **kwargs):
    size = args[2] if len(args) > 2 else kwargs.get("size")
    indices = args[0] if args else kwargs.get("indices")
    values = args[1] if len(args) > 1 else kwargs.get("values")
    if (
        size is not None
        and len(size) == 2
        and isinstance(values, torch.Tensor)
        and values.device.type == "webgpu"
        and values.ndim == 1
        and not values.requires_grad
        and not kwargs.get("requires_grad")
        and isinstance(indices, torch.Tensor)
        and indices.device == values.device
        and indices.shape == (2, values.numel())
        and str(kwargs.get("device") or values.device)
        in ("cuda", "cuda:0", "webgpu", "webgpu:0")
    ):
        return DeviceSparse(
            indices.long(),
            values.to(kwargs.get("dtype") or values.dtype),
            size,
            bool(kwargs.get("is_coalesced")),
        )
    if size is None or len(size) != 2 or math.prod(size) <= 2**31 - 1:
        return _native_coo(*args, **kwargs)
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 1
        or values.requires_grad
        or kwargs.get("requires_grad")
        or values.device.type != "cpu"
        or str(kwargs.get("device") or "cpu") != "cpu"
        or not isinstance(indices, torch.Tensor)
        or indices.shape != (2, values.numel())
    ):
        return _native_coo(*args, **kwargs)
    from scipy.sparse import coo_matrix

    values = values.to(kwargs.get("dtype") or values.dtype)
    return LargeSparse(
        coo_matrix(
            (values.numpy(force=True), tuple(indices.numpy())), shape=tuple(size)
        )
    )


def install():
    torch.sparse_coo_tensor = sparse_coo_tensor


class DeviceSparse(torch.Tensor):
    """Two-dimensional COO assembly and CSR matrix-vector products on WebGPU."""

    @staticmethod
    def __new__(cls, indices, values, shape, coalesced=False, csr=None):
        self = torch.Tensor._make_wrapper_subclass(
            cls, tuple(shape), dtype=values.dtype, device="meta"
        )
        self.coords = indices
        self.data_values = values
        self.canonical = coalesced
        self.csr = csr
        return self

    @property
    def device(self):
        return self.data_values.device

    @property
    def is_cuda(self):
        return True

    @property
    def layout(self):
        return torch.sparse_csr if self.csr is not None else torch.sparse_coo

    @classmethod
    def from_cpu(cls, matrix):

        csr = None
        if matrix.layout == torch.sparse_csr:
            csr = tuple(
                a.int().cuda() for a in (matrix.crow_indices(), matrix.col_indices())
            )
            matrix = matrix.to_sparse_coo()
        return cls(
            matrix._indices().cuda(),
            matrix._values().cuda(),
            matrix.shape,
            matrix.is_coalesced(),
            csr,
        )

    def cpu(self):
        matrix = _native_coo(
            self.coords.cpu(),
            self.data_values.cpu(),
            self.shape,
            is_coalesced=self.canonical,
        )
        return matrix.to_sparse_csr() if self.csr is not None else matrix

    def coalesce(self):
        if self.canonical:
            return self
        return DeviceSparse.from_cpu(self.cpu().coalesce())

    def is_coalesced(self):
        return self.canonical

    def indices(self):
        if not self.canonical:
            raise RuntimeError("Coalesce sparse tensor before reading indices")
        return self.coords

    def values(self):
        if not self.canonical:
            raise RuntimeError("Coalesce sparse tensor before reading values")
        return self.data_values

    def to_sparse_csr(self):
        if self.csr is not None:
            return self
        return DeviceSparse.from_cpu(self.cpu().to_sparse_csr())

    __torch_function__ = torch._C._disabled_torch_function_impl

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        x = args[0]
        name = func.__name__
        if name in ("detach.default", "alias.default"):
            return cls(x.coords, x.data_values, x.shape, x.canonical, x.csr)
        if name in ("transpose.int", "t.default"):
            if name == "transpose.int" and args[1] % 2 == args[2] % 2:
                return cls(x.coords, x.data_values, x.shape, x.canonical, x.csr)
            return cls(
                torch.stack((x.coords[1], x.coords[0])), x.data_values, x.shape[::-1]
            )
        if name == "sum.dim_IntList" and len(args[1]) == 1:
            axis = args[1][0] % 2
            total = torch.zeros(x.shape[1 - axis], device=x.device, dtype=x.dtype)
            total.scatter_add_(0, x.coords[1 - axis], x.data_values)
            return total.unsqueeze(axis) if len(args) > 2 and args[2] else total
        if name == "mul_.Tensor":
            scale = args[1]
            if scale.ndim == 2 and scale.shape == (x.shape[0], 1):
                factors = scale[:, 0].index_select(0, x.coords[0])
            else:
                factors = scale.expand(x.shape)[x.coords[0], x.coords[1]]
            x.data_values.mul_(factors)
            return x
        if (
            name == "mv.default"
            and x.dtype == torch.float32
            and args[1].dtype == torch.float32
        ):
            if args[1].shape != (x.shape[1],) or args[1].device != x.device:
                raise RuntimeError("Incompatible sparse matrix and vector")
            products = x.data_values * args[1].index_select(0, x.coords[1])
            out = torch.zeros(x.shape[0], dtype=products.dtype, device=x.device)
            return out.scatter_add_(0, x.coords[0], products)
        raise NotImplementedError(f"WebGPU sparse matrices do not implement {func}")
