import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(
    out_ptr,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    # linspace(0, 1, n): value_i = i / (n - 1) for n > 1
    denom = n - 1
    val = offs.to(tl.float32) / denom.to(tl.float32)
    res = tl.sin(val) / tl.cos(val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty(n, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _linspace_tan_kernel[grid](out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
