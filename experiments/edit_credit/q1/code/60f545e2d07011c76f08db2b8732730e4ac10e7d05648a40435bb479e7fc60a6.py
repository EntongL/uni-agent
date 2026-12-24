import math

import torch
import triton
import triton.language as tl


@triton.jit
def _log2_add_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.load(y_ptr + offs, mask=mask)
    res = tl.log2(xv) + yv
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(y)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log2_add_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
