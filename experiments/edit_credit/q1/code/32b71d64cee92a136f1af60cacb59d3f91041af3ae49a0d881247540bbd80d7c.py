import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    sq = x * x
    # erf-based GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    sq_gelu = 0.5 * sq * (1.0 + tl.math.erf(sq * 0.7071067811865476))
    tl.store(y_ptr + offs, sq_gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
