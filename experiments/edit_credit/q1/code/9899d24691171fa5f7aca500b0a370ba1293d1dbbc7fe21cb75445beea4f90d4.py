import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_row_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x1 = tl.load(X1 + row * N + offs, mask=mask, other=0.0)
    x2 = tl.load(X2 + row * N + offs, mask=mask, other=0.0)
    diff = x1 - x2
    # For masked-out columns the factor must be 1.0 so it does not affect the product.
    diff = tl.where(mask, diff, 1.0)
    res = tl.prod(diff, 0)
    tl.store(OUT + row, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        R, N = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_row_kernel[(R,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
