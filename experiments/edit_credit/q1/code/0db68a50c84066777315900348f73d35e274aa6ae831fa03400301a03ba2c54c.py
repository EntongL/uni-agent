import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N + offs
    a = tl.load(X1 + base, mask=mask, other=0.0)
    b = tl.load(X2 + base, mask=mask, other=0.0)
    d = a - b

    nzero = tl.sum(tl.where(mask & (d == 0.0), 1.0, 0.0), axis=0)
    sign = tl.where(d < 0.0, -1.0, 1.0)
    negcnt = tl.sum(tl.where(mask & (sign < 0.0), 1.0, 0.0), axis=0)
    dsafe = tl.where(mask & (d != 0.0), d, 1.0)
    lsum = tl.sum(tl.log(tl.abs(dsafe)), axis=0)

    out = tl.exp(lsum - nzero * 50.0)
    out = tl.where(negcnt < 0.5, out, -out)
    out = tl.where(nzero > 0.5, 0.0, out)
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
