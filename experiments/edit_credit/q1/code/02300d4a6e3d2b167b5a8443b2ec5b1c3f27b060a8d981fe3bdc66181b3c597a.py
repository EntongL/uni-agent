import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(X, Out, M, N):
    # One program per column. Sequential prefix product down the rows (dim 0).
    col = tl.program_id(0)
    prod = 1.0
    for i in range(M):
        ptr = X + i * N + col
        val = tl.load(ptr)
        prod = prod * val
        tl.store(Out + i * N + col, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        _cumprod_dim0_kernel[(N,)](x, out, M, N)
        return out
