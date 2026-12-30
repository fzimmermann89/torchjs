"""Integer indexing of regular tensors through native WebGPU dispatch."""

import native_kernels
import torch

WEBGPU = torch.device("webgpu:0")
DTYPES = (torch.float32, torch.complex64, torch.int64)


def readbacks():
    return native_kernels.stats.readbacks


def same(actual, expected):
    assert type(actual) is torch.Tensor and actual.device == WEBGPU
    torch.testing.assert_close(actual.cpu(), expected)


def fails(error, operation):
    try:
        operation()
    except error:
        return
    raise AssertionError("Invalid operation succeeded")


def example(shape, dtype):
    x = torch.arange(torch.Size(shape).numel()).reshape(shape).to(dtype)
    if dtype == torch.int64:
        x = x * (2**33 + 1) - 7
    return x * (1 - 2j) if dtype.is_complex else x


def check_storage():
    singleton = torch.tensor(2**42).expand(1)
    assert singleton.stride() == (0,)
    same(singleton.cuda(), singleton)
    signed = torch.tensor([-(2**63), -(2**32) - 1, -1, 0, 2**31, 2**63 - 1])
    values = signed.cuda()
    assert values.dtype == torch.int64
    same(values, signed)
    same(values.reshape(2, 3).T, signed.reshape(2, 3).T)
    same(values + 1, signed + 1)
    assert values[-1].item() == 2**63 - 1 and values[0].item() == -(2**63)
    strided = torch.empty_strided((2, 3), (1, 4), dtype=torch.int64, device="cuda")
    strided.copy_(values.reshape(2, 3))
    assert strided.stride() == (1, 4)
    same(strided, signed.reshape(2, 3))
    assert torch.empty(0, dtype=torch.int64, device="cuda").cpu().shape == (0,)
    same(torch.ones(4, device="cuda").long(), torch.ones(4).long())
    same(torch.arange(4, device="cuda").float(), torch.arange(4).float())


def check_alias():
    x = torch.tensor([1 + 3j, 2 + 4j], dtype=torch.complex64).cuda()
    assert x.conj().is_conj()
    assert x.conj().clone().cpu().tolist() == [1 - 3j, 2 - 4j]
    assert x.conj().imag.cpu().tolist() == [-3.0, -4.0]
    x.imag.fill_(0.25)
    torch.view_as_real(x)[..., 0].fill_(42)
    assert x.cpu().tolist() == [42 + 0.25j] * 2
    fails(RuntimeError, lambda: x.as_strided((3,), (1,)).cpu())
    index = torch.tensor([1, 0]).cuda()
    host = x.cpu()
    same(x.conj()[index], host.conj()[[1, 0]])
    same(x.conj().imag[index], host.conj().imag[[1, 0]])
    same(torch.zeros_like(x).index_add_(0, index, x.conj()), host.conj()[[1, 0]])


def check_select():
    for dtype in DTYPES:
        x = example((3, 4), dtype)
        for source in (x, x[:, 1:].T):
            view = x.cuda() if source is x else x.cuda()[:, 1:].T
            for index_dtype in (torch.int32, torch.int64):
                index = torch.tensor([2, 0, 0], dtype=index_dtype)
                idx = index.cuda()
                for dim in (0, -1):
                    same(view.index_select(dim, idx), source.index_select(dim, index))
            index = torch.tensor([[2, 0, 1], [0, 1, 1]])
            idx = index.cuda()
            for dim, i, j in ((0, index, idx), (1, index.T, idx.T)):
                same(view.gather(dim, j), source.gather(dim, i))
        grid = torch.tensor([[3, 1, 1]])
        same(
            torch.take_along_dim(x.cuda(), grid.cuda(), 1),
            torch.take_along_dim(x, grid, 1),
        )
    data = torch.arange(12.0, device="cuda").reshape(3, 4)
    for bad in (-1, 4, 2**32 + 1, -(2**32)):
        index = torch.tensor([bad]).cuda()
        fails(
            (IndexError, RuntimeError), lambda index=index: data.index_select(1, index)
        )
        fails(
            (IndexError, RuntimeError),
            lambda index=index: data.gather(1, index.view(1, 1)),
        )
        fails(
            (IndexError, RuntimeError),
            lambda index=index: data.scatter_add_(1, index.view(1, 1), data[:1, :1]),
        )
    empty = torch.empty(0, dtype=torch.int64, device="cuda")
    assert data.index_select(1, empty).shape == (3, 0)
    assert data[empty].shape == (0, 4)
    scalar = torch.tensor(5.0).cuda()
    assert scalar.gather(0, torch.tensor(0).cuda()).item() == 5


def check_advanced():
    """Adjacent, separated and broadcast indices with basic slices around them."""
    cases = (
        (slice(None), torch.tensor([[-1], [1]]), torch.tensor([1, 0, -2])),
        (torch.tensor([1, 0, 1]), slice(None), torch.tensor([2, -1, -1])),
        (slice(None), torch.tensor([[-1, 1], [0, -2]])),
        (slice(None), slice(None), torch.tensor([2, 0, 2]), slice(None)),
        (
            slice(None),
            torch.tensor([[0], [-1]]),
            torch.tensor([0, 2, 2]),
            torch.tensor([2, -1, -1]),
        ),
        (Ellipsis, torch.tensor([1, 0])),
    )
    for dtype in DTYPES:
        # A source that is not contiguous, so offsets must follow its strides.
        base = example((2, 3, 4, 5, 2), dtype)
        host, x = base.transpose(1, 2), base.cuda().transpose(1, 2)
        for key in cases:
            gpu_key = tuple(k.cuda() if torch.is_tensor(k) else k for k in key)
            expected = host[key]
            before = readbacks()
            first = x[gpu_key]
            assert readbacks() == before + 1
            again = x[gpu_key]
            assert readbacks() == before + 1
            same(first, expected)
            same(again, expected)
            before = readbacks()
            from_host = x[key]
            assert readbacks() == before
            same(from_host, expected)

            put = torch.ops.aten.index_put.default
            slots = [k if torch.is_tensor(k) else None for k in key]
            if key[0] is Ellipsis:
                slots = [None] * (host.ndim - 1) + slots[1:]
            slots_gpu = [None if k is None else k.cuda() for k in slots]
            same(put(x, slots_gpu, first, True), put(host, slots, expected, True))
            same(x, host)
            target, target_gpu = host.clone(), x.clone()
            torch.ops.aten.index_put_.default(target, slots, expected[..., :1], True)
            torch.ops.aten.index_put_.default(
                target_gpu, slots_gpu, first[..., :1], True
            )
            same(target_gpu, target)
            if dtype != torch.int64:
                leaf = x.detach().requires_grad_()
                (grad,) = torch.autograd.grad(leaf[gpu_key], leaf, first)
                same(grad, put(torch.zeros_like(host), slots, expected, True))


def check_mutated_index():
    source = torch.arange(24.0).reshape(2, 3, 4)
    x = source.cuda()
    row = torch.tensor([[-1], [1]]).cuda()
    col = torch.tensor([1, 0, -2]).cuda()
    x[:, row, col]
    col[:1].copy_(torch.tensor([3]).cuda())
    same(x[:, row, col], source[:, row.cpu(), torch.tensor([3, 0, -2])])
    for bad in (2**40, 4, -5):
        col[:1].copy_(torch.tensor([bad]).cuda())
        fails((IndexError, RuntimeError), lambda: x[:, row, col])
    fails((IndexError, RuntimeError), lambda: x[:, torch.tensor([3])])
    fails(
        (IndexError, RuntimeError),
        lambda: x[:, row, torch.tensor([0, 1, 2]).cuda()[:2], row[:0]],
    )

    x = torch.arange(5.0, device="cuda")
    for dtype in (torch.int32, torch.int64):
        host = torch.tensor([3, 0], dtype=dtype)
        idx = host.cuda()
        host.fill_(4)
        first = x.index_select(0, idx)
        reads = readbacks()
        second = x.index_select(0, idx)
        assert readbacks() == reads
        assert first.cpu().tolist() == second.cpu().tolist() == [3, 0]
    idx[:1].copy_(torch.tensor([2]).cuda())
    reads = readbacks()
    first, second = x.index_select(0, idx), x.index_select(0, idx)
    assert readbacks() == reads + 1
    assert first.cpu().tolist() == second.cpu().tolist() == [2, 0]

    # A CPU index can change through NumPy without a new version.
    source = torch.arange(24.0).reshape(2, 3, 4)
    idx = torch.tensor([2, 0, 2])
    same(source.cuda()[:, idx], source[:, idx])
    idx.numpy()[0] = 1
    same(source.cuda()[:, idx], source[:, idx])


def check_masks():
    values = torch.arange(12.0).reshape(3, 4)
    for mask in (torch.tensor([[True], [False], [True]]), values < 0):
        same(
            torch.masked_select(values.cuda(), mask.cuda()), values.masked_select(mask)
        )
    same(
        torch.masked_select(values[0, 0].cuda(), torch.tensor(True).cuda()),
        values.flatten()[:1],
    )

    mask = torch.tensor(
        [
            [False, True, True],
            [True, False, True],
            [False, False, False],
            [True, True, False],
        ]
    )
    gpu_mask = mask.cuda()
    same(gpu_mask.nonzero(), mask.nonzero())
    same(gpu_mask.T.nonzero(), mask.T.nonzero())
    # More than one level of the prefix sum, with incomplete blocks.
    large = (torch.arange(70007) * 7919 % 13 < 4).reshape(7, -1)
    same(large.cuda().nonzero(), large.nonzero())
    counts = torch.tensor([[0, 2**32], [-1, 0]])
    same(counts.cuda().nonzero(), counts.nonzero())
    assert torch.zeros(3, dtype=torch.bool).cuda().nonzero().shape == (0, 1)
    for dtype in DTYPES:
        base = example((2, 3, 4, 5), dtype)
        host, x = base.transpose(1, 2), base.cuda().transpose(1, 2)
        expected = host[:, mask]
        first = x[:, gpu_mask]
        reads = readbacks()
        second = x[:, gpu_mask]
        host_mask = x[:, mask]
        x[:, gpu_mask] = first + 1
        assert readbacks() == reads
        for result in (first, second, host_mask):
            same(result, expected)
        updated = host.clone()
        updated[:, mask] += 1
        same(x, updated)
    gpu_mask[0].copy_(torch.tensor([True, True, True]).cuda())
    mask[0] = True
    same(x[:, gpu_mask], updated[:, mask])
    fails((IndexError, RuntimeError), lambda: x[gpu_mask])
    x = torch.arange(4.0, device="cuda")
    assert x[[False, True, False, True]].cpu().tolist() == [1, 3]


def check_writes():
    for dtype in DTYPES:
        x = torch.arange(4, device="cuda").float().to(dtype)
        alias = x[:]
        assert x.unsqueeze_(0) is x and x.shape == (1, 4)
        assert x.squeeze_(0) is x and alias.shape == (4,)
        x[[True, False, True, False]] = torch.tensor([5, 6], dtype=dtype).cuda()
        assert alias.cpu().tolist() == [5, 1, 6, 3]
        idx = torch.tensor([1, 1]).cuda()
        x.scatter_reduce_(0, idx, x[::2].clone(), "sum", include_self=True)
        assert alias.cpu().tolist() == [5, 12, 6, 3]
        x.scatter_reduce_(0, idx, x[::2].clone(), "sum", include_self=False)
        assert alias.cpu().tolist() == [5, 11, 6, 3]
        # Source and destination share storage.
        x[idx] = x[::3]
        assert alias.cpu().tolist() == [5, 3, 6, 3]

        source = example((2, 3, 4), dtype)
        updates = example((2, 2, 4), dtype) + 10
        x, values, index = source.cuda(), updates.cuda(), torch.tensor([2, 0])
        reads = readbacks()
        x[:, index] = values
        assert readbacks() == reads
        source[:, index] = updates
        same(x, source)

        # Boundary carries and repeated targets.
        repeated = torch.tensor([1, 1, 0])
        same(
            source.cuda().index_add(1, repeated.cuda(), source.cuda()),
            source.index_add(1, repeated, source),
        )
    x = source.float()
    index = torch.tensor([1, 1, 0])
    same(
        x.cuda().index_add(1, index.cuda(), x.cuda(), alpha=2),
        x.index_add(1, index, x, alpha=2),
    )
    carry = torch.tensor([2**32 - 1, -1, 2**62])
    target = torch.zeros(3, dtype=torch.int64)
    where = torch.zeros(3, dtype=torch.int64)
    same(
        target.cuda().scatter_add_(0, where.cuda(), carry.cuda()),
        target.scatter_add_(0, where, carry),
    )


def check_scatter():
    for dtype in DTYPES:
        x = example((3, 4), dtype)
        src = (x + 10).T.contiguous().T
        # Column two of the first case overwrites one element twice.
        index = torch.tensor([[2, 0, 1], [0, 2, 1]])
        for dim in (0, -1):
            gpu, idx, values = x.cuda(), index.cuda(), src.cuda()
            for op in (torch.scatter, torch.scatter_add):
                same(op(gpu, dim, idx, values), op(x, dim, index, src))
            same(gpu, x)
            same(gpu.scatter(dim, idx, 3), x.scatter(dim, index, 3))
            same(gpu.T.scatter_(dim, idx, 3), x.T.clone().scatter_(dim, index, 3))
    # Many writers of few elements: the last one must win on every run.
    index = torch.arange(20000) % 7
    values = torch.arange(20000.0) * (1 - 1j)
    x = torch.zeros(7, dtype=torch.complex64)
    for _ in range(3):
        same(
            x.cuda().scatter(0, index.cuda(), values.cuda()),
            x.scatter(0, index, values),
        )
    fails(
        RuntimeError,
        lambda: (
            x.cuda()[:1].expand(3).scatter_(0, index[:3].cuda() * 0, values[:3].cuda())
        ),
    )


def check_gradients():
    x = torch.randn(3, 4, dtype=torch.complex64)
    src = torch.randn(3, 4, dtype=torch.complex64)
    vector = torch.tensor([2, 0, 2, 1])
    grid = torch.tensor([[2, 0, 1, 1], [0, 2, 1, 1]])
    operations = (
        lambda a, b, v, g: a.index_select(0, v) * b[v],
        lambda a, b, v, g: a.gather(0, g) * b.gather(0, g),
        lambda a, b, v, g: a.index_add(0, v[:3], b),
        lambda a, b, v, g: a.scatter_add(0, g, b[:2]),
        lambda a, b, v, g: a.scatter(0, g[:, :2], b[:2, :2]),
        lambda a, b, v, g: a.index_put((v[:2],), b[:2]),
    )
    for operation in operations:
        results = []
        for move in (lambda t: t, lambda t: t.cuda()):
            a, b = (move(t).requires_grad_() for t in (x, src))
            out = operation(a, b, move(vector), move(grid))
            grads = torch.autograd.grad(out, (a, b), torch.ones_like(out))
            results.append([t.detach().cpu() for t in (out, *grads)])
        for actual, expected in zip(*results[::-1], strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def check_scalar_reads():
    for dtype in DTYPES:
        x = torch.tensor([1, 2], dtype=dtype).cuda()
        scalar = x[0]
        assert scalar.item() == 1
        before = readbacks()
        assert scalar.item() == 1 and readbacks() == before
        x[:1].copy_(torch.tensor([3], dtype=dtype).cuda())
        assert scalar.item() == 3


def check_finite_reductions():
    def repeated(t):
        return bool(((t.amax(0) - t.amin(0)) <= 0).all())

    x = torch.tensor([[3.0, 2.0, 1.0]]).cuda()
    assert repeated(x)
    x.detach()[:, 1].fill_(float("inf"))
    assert not repeated(x)
    assert not repeated(torch.tensor([[float("nan"), 1.0]]).cuda())
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).cuda()
    assert not repeated(x)
    first = x[:1].amax(0)
    x[:1].fill_(0)
    assert not bool(((first - x[:1].amin(0)) <= 0).all())


for check in (
    check_storage,
    check_alias,
    check_select,
    check_advanced,
    check_mutated_index,
    check_masks,
    check_writes,
    check_scatter,
    check_gradients,
    check_scalar_reads,
    check_finite_reductions,
):
    check()
    print(check.__name__, "passed")
