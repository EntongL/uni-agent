import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem2_f64(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xf = tl.load(x_ptr + offs, mask=mask)
    lf = tl.log2(xf)
    lf = tl.where(lf >= 0.0, lf, 0.0)
    lf = tl.where(lf <= 10000.0, lf, 10000.0)
    m = tl.floor(lf).to(tl.int32)
    k4 = tl.where(m & 1, 0.25, 1.0)
    r = 2.0 * tl.sqrt(tl.sqrt(xf * k4))
    r = tl.where(r >= 4.0, r - 4.0, r)
    r = tl.where(r < 2.0, r + 2.0, r)
    r = tl.where(r >= 4.0, r - 4.0, r)
    tl.store(out_ptr + offs, r, mask=mask)


def _grid(n, b):
    return (n + b - 1) // b


def _run(xf):
    n = xf.numel()
    if n == 0:
        return xf
    if n <= 1024:
        b = n if n >= 32 else 32
    else:
        b = 1024
    out = torch.empty_like(xf)
    _log2_rem2_f64[(_grid(n, b),)](xf, out, n, BLOCK_SIZE=b)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x64 = x.to(torch.float64)
        y64 = _run(x64)
        return y64.view_as(x).to(x.dtype)
