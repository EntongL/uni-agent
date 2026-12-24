import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, n, BLOCK_SIZE: tl.constexpr):
    """Compute tan(linspace(0, 1, n)) into out for n >= 1."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    # torch.linspace(0, 1, n): element i = i / (n - 1) for n > 1, else 0
    step = tl.where(n > 1, 1.0 / (n - 1), 0.0)
    vals = offs.to(tl.float32) * step
    res = tl.sin(vals) / tl.cos(vals)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty((n,), device=x.device, dtype=torch.float32)
        if n == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _linspace_tan_kernel[grid](out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
