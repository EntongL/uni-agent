import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < X1.shape[1]
    x1 = tl.load(X1 + row * X1.stride(0) + offs, mask=mask)
    x2 = tl.load(X2 + row * X2.stride(0) + offs, mask=mask)
    diff = x1 - x2
    prod = tl.prod(diff, axis=0)
    tl.store(OUT + row, prod)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M = x1.shape[0]
        N = x1.shape[1]
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = _next_pow2(N)
        _prod_kernel[(M,)](x1, x2, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
