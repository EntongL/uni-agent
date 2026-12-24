import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT,
                 BLOCK_SIZE: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = X1 + row * ROWS
    a = tl.load(base + offs)
    b = tl.load(X2 + row * ROWS + offs)
    diff = a - b
    prod = tl.prod(diff, axis=0)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        rows, cols = x1.shape
        out = torch.empty((rows,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(cols)
        _prod_kernel[(rows,)](x1, x2, out, BLOCK_SIZE=BLOCK_SIZE, ROWS=cols)
        return out
