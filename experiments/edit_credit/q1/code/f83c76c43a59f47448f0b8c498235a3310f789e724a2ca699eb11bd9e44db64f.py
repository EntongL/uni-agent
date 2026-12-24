import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x1 = tl.load(X1 + row * N + offs, mask=mask, other=1.0).to(tl.float64)
    x2 = tl.load(X2 + row * N + offs, mask=mask, other=1.0).to(tl.float64)
    diff = x1 - x2
    logsum = tl.sum(tl.math.log(tl.abs(diff)), axis=0)
    sign = tl.sum(tl.where(diff < 0, -1.0, 1.0), axis=0)
    prod = tl.math.exp(logsum) * tl.math.exp(sign * tl.math.log(2.0))
    tl.store(OUT + row, prod.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty(M, device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
