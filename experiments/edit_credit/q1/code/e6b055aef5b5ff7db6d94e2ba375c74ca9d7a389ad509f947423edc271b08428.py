import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, n):
    pid = tl.program_id(0)
    # out is 1D of size n; each program handles a tile
    offs = pid * 128 + tl.arange(0, 128)
    mask = offs < n
    # linspace(0, 1, n): value i is i / (n - 1)
    denom = (n - 1).to(tl.float32)
    vals = tl.where(mask, offs.to(tl.float32) / denom, 0.0)
    result = tl.math.tan(vals)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty(n, device=x.device, dtype=torch.float32)
        grid = (1,)
        _linspace_tan_kernel[grid](out, n)
        return out
