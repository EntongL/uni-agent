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
    a = tl.load(base + offs).to(tl.float64)
    b = tl.load(X2 + row * ROWS + offs).to(tl.float64)
    diff = a - b
    sign = tl.where(diff < 0.0, -1.0, 1.0)
    sign = tl.where(diff == 0.0, 0.0, sign)
    log_abs = tl.log(tl.abs(diff))
    log_sum = tl.sum(log_abs, axis=0)
    sign_prod = tl.sum(sign, axis=0)
    has_zero = tl.sum(sign == 0.0, axis=0) > 0.0
    prod = tl.exp(log_sum) * sign_prod
    prod = tl.where(has_zero, 0.0, prod)
    tl.store(OUT + row, prod.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        rows, cols = x1.shape
        out = torch.empty((rows,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(cols)
        _prod_kernel[(rows,)](x1, x2, out, BLOCK_SIZE=BLOCK_SIZE, ROWS=cols)
        return out
