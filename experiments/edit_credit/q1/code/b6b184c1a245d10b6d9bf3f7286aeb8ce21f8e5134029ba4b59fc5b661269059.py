import torch
import triton
import triton.language as tl


@triton.jit
def _bankers_round(y):
    # torch.round is round-half-to-even (banker's rounding).
    f = tl.floor(y)
    frac = y - f
    # distance to nearest integer
    d = tl.abs(frac - 0.5)
    # if frac < 0.5 round down, if frac > 0.5 round up,
    # if frac == 0.5 round to even
    r = tl.where(frac < 0.5, f, f + 1.0)
    even = (f % 2.0) == 0.0
    r = tl.where(d < 1e-7, tl.where(even, f, f + 1.0), r)
    return r


@triton.jit
def _log1p_round_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.log(x + 1.0)
    y = _bankers_round(y)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log1p_round_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
