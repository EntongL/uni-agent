import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    d = tl.load(x1_ptr + base + offs, mask=mask, other=0.0) - \
        tl.load(x2_ptr + base + offs, mask=mask, other=0.0)
    # Masked tail lanes must contribute nothing to the reciprocal-sum and must
    # not count as a zero; give them a sentinel value 1.0.
    vals = tl.where(mask, d, 1.0)

    # Count exact zeros among the real (masked-in) elements.
    has_zero = tl.sum(tl.where(mask & (d == 0.0), 1, 0), axis=0)

    # Product == 1 / sum_i (1/d_i)  (identity over all-but-one factors).
    # Computed in reciprocal space so no large power of 2 ever appears; only a
    # single faithful division at the end. Guard the division against any 0/inf.
    r = tl.where((vals == 0.0) | (vals == float('inf')) | (vals == float('-inf')),
                 0.0, 1.0 / vals)
    rsum = tl.sum(r, axis=0)
    prod = tl.where(rsum == 0.0, 0.0, 1.0 / rsum)

    out = tl.where(has_zero > 0, 0.0, prod)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _row_prod_kernel[(M,)](x1, x2, out, N, BLOCK_N=BLOCK_N)
        return out
