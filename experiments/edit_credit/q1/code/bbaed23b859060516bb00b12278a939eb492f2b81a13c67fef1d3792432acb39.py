import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# Softmax along dim=1 (row) then sigmoid pointwise.
# Each program handles one row of length N (feature dim).
@triton.jit
def _softmax_sigmoid_row_kernel(
    x_ptr,          # *fp32 [M, N] contiguous (dim=1 is inner)
    out_ptr,        # *fp32 [M, N]
    N: tl.constexpr,   # feature length (dim=1), static small pow2-friendly via mask
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # softmax over the row
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    p = e / s

    # sigmoid pointwise
    sig = tl.sigmoid(p)

    obase = out_ptr + row * N
    tl.store(obase + offs, sig, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.float()
        M, N = xf.shape
        out = torch.empty_like(xf)
        BLOCK_N = _next_pow2(N)
        _softmax_sigmoid_row_kernel[(M,)](xf, out, N, BLOCK_N=BLOCK_N)
        return out
