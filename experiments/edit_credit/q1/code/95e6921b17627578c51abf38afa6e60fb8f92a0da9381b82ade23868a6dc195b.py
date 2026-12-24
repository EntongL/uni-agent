import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_combine(a, b):
    return a * b


@triton.jit
def _row_prod_kernel(X1, X2, OUT,
                     COLS,
                     R: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, R * C)
    x1 = tl.load(X1 + row * COLS + offs)
    x2 = tl.load(X2 + row * COLS + offs)
    x = x1 - x2
    x = tl.reshape(x, (R, C))
    prod = tl.reduce(x, 0, _mul_combine)
    prod = tl.reduce(prod, 0, _mul_combine)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        ROWS, COLS = x1.shape
        out = torch.empty(ROWS, dtype=x1.dtype, device=x1.device)
        R = 1
        C = 1
        while C < COLS:
            C *= 2
            R *= 2
        _row_prod_kernel[(ROWS,)](x1, x2, out, COLS, R=R, C=C)
        return out
