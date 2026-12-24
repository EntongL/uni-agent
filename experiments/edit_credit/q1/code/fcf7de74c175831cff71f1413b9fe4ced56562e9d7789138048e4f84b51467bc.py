import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(X, OUT, M, N, MAX_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Single program performs a sequential scan along dim 0 for all N columns.
    offs_n = tl.arange(0, BLOCK_N)
    nmask = offs_n < N

    acc = tl.full((BLOCK_N,), 1.0, dtype=X.dtype.element_ty)
    for row in tl.static_range(MAX_M):
        rowmask = (row < M) & nmask
        xrow = tl.load(X + row * N + offs_n, mask=rowmask, other=1.0)
        acc = acc * xrow
        tl.store(OUT + row * N + offs_n, acc, mask=rowmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        MAX_M = triton.next_power_of_2(M)
        _cumprod_dim0_kernel[(1,)](x, out, M, N, MAX_M=MAX_M, BLOCK_N=BLOCK_N)
        return out
