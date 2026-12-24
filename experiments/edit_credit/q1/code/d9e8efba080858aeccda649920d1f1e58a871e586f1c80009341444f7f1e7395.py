import math

import torch
import triton
import triton.language as tl


@triton.jit
def _max_deg2rad_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    rmask = tl.full((), 1, dtype=tl.int1)
    nmask = tl.arange(0, BLOCK_N) < N
    mx = tl.full((), float('-inf'), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_N)
    for start in range(0, N, BLOCK_N):
        idx = start + offs
        valid = idx < N
        vals = tl.load(base + idx, mask=valid, other=float('-inf'))
        mx = tl.maximum(mx, vals)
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
        _max_deg2rad_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
