import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(X1 + row * N + offs, mask=mask, other=1.0)
    b = tl.load(X2 + row * N + offs, mask=mask, other=1.0)
    d = a - b

    # Product via sign * exp(sum(log|d|)). log(0) = -inf -> exp(-inf) = 0.
    ad = tl.abs(d)
    logsum = tl.sum(tl.log(ad), axis=0)
    neg = tl.sum(tl.where(d < 0, 1, 0), axis=0)
    sign = tl.where(neg % 2 == 0, 1.0, -1.0)
    prod = sign * tl.exp(logsum)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
