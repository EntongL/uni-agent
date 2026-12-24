import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(n, out_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    # linspace(0, 1, n): value i is i / (n - 1)
    denom = n - 1
    vals = tl.where(mask, offs.to(tl.float32) / denom, 0.0)
    result = tl.sin(vals) / tl.cos(vals)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty((1, n), device=x.device, dtype=torch.float32)
        BLOCK = 16
        grid = (1,)
        _linspace_tan_kernel[grid](n, out, BLOCK=BLOCK)
        return out
