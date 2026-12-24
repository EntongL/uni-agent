import math

import torch
import triton
import triton.language as tl


@triton.jit
def _max_deg2rad_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    mx = tl.max(vals, 0)
    res = mx * (3.141592653589793 / 180.0)
    tl.store(Out + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        if BLOCK_N < 16:
            BLOCK_N = 16
        _max_deg2rad_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
