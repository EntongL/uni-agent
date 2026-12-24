import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_row_kernel(X1, X2, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(X1 + base + offs, mask=mask, other=1.0)
    b = tl.load(X2 + base + offs, mask=mask, other=1.0)
    f = tl.where(mask, a - b, 1.0)
    cp = tl.cumprod(f, 0)
    last = tl.sum(tl.where(offs == BLOCK_SIZE - 1, cp, 0.0))
    tl.store(OUT + row, last)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = min(triton.next_power_of_2(N), 1024)
        _prod_row_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
