"""Strided WebGPU copies preserve storage even without arithmetic for a dtype."""

import torch

for dtype in (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
):
    host = torch.arange(-23, 22).to(dtype).view(5, 9)
    if dtype.is_complex:
        host.imag.copy_(host.real.flip(0))
    x = host.cuda()
    for data, ref in ((x, host), (x.T, host.T), (x[1:, 1::2], host[1:, 1::2])):
        torch.testing.assert_close(data.clone().cpu(), ref, atol=0, rtol=0)
    x[:, 1::2].copy_(x[:, 0::2][:, :4].clone())
    host[:, 1::2].copy_(host[:, 0::2][:, :4].clone())
    torch.testing.assert_close(x.cpu(), host, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.stack([x, x], 1).cpu(), torch.stack([host, host], 1), atol=0, rtol=0
    )
    torch.testing.assert_close(
        torch.zeros_like(x).cpu(), torch.zeros_like(host), atol=0, rtol=0
    )
