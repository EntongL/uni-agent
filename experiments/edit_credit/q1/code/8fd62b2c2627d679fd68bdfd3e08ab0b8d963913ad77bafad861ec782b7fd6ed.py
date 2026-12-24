import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(X1, X2, OUT,
                     ROWS, COLS,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    base = row * COLS
    x1 = tl.load(X1 + base + offs, mask=mask, other=0.0)
    x2 = tl.load(X2 + base + offs, mask=mask, other=0.0)
    x = x1 - x2
    x = tl.where(mask, x, 1.0)
    prod = tl.prod(x, axis=0)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        ROWS, COLS = x1.shape
        out = torch.empty(ROWS, dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(COLS)
        _row_prod_kernel[(ROWS,)](x1, x2, out, ROWS, COLS, BLOCK_SIZE=BLOCK_SIZE)
        return out
