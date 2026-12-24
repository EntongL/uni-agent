import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_diff_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(X1 + base + offs, mask=mask, other=1.0)
    b = tl.load(X2 + base + offs, mask=mask, other=1.0)
    d = a - b
    d = tl.where(mask, d, 1.0)
    prod = tl.prod(d, axis=0)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_prod_diff_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
