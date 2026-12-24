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
    d = x1 - x2

    # zero handling (exact branch): any masked-in d == 0 -> product is 0
    has_zero = tl.sum(tl.where(mask & (d == 0.0), 1.0, 0.0), 0)
    if has_zero == 0.0:
        # product of N values = sign * exp(sum(log|d|))
        neg = d < 0.0
        neg_count = tl.sum(tl.where(mask & neg, 1.0, 0.0), 0)
        sign = tl.where(neg_count % 2.0 == 0.0, 1.0, -1.0)
        mag = tl.abs(d)
        mag = tl.where(mask, mag, 1.0)  # masked-out -> log(1)=0, no effect
        logsum = tl.sum(tl.log(mag), 0)
        val = sign * tl.exp(logsum)
    else:
        val = 0.0
    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        R, N = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_row_kernel[(R,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
