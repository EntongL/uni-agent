import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # out[i] = tan(linspace(0, 1, n)[i]) = tan(i / (n - 1))
    # tan(x) = sin(x) / cos(x); on x in [0, 1] rad, cos(x) != 0.
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    step = 1.0 / (n - 1)
    vals = offs.to(tl.float32) * step
    s = tl.sin(vals)
    c = tl.cos(vals)
    res = s / c
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty((n,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _linspace_tan_kernel[grid](out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
