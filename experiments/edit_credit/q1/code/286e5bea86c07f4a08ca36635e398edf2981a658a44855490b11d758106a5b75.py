import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul(x, y):
    return x * y


@triton.jit
def _prod_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N + offs
    a = tl.load(X1 + base, mask=mask, other=0.0)
    b = tl.load(X2 + base, mask=mask, other=0.0)
    d = a - b
    d = tl.where(mask, d, 1.0)  # masked lanes are the multiplicative identity
    out = tl.reduce(d, 0, _mul)
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
