import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_row_diff_kernel(X1, X2, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < N
    a = tl.load(X1 + offs, mask=mask, other=0.0)
    b = tl.load(X2 + offs, mask=mask, other=0.0)
    d = a - b
    # product of a row via log-sum-exp of |d| times sign(d)
    ad = tl.abs(d)
    logsum = tl.sum(tl.log(ad), 0)
    mag = tl.exp(logsum)
    sg = tl.where(d >= 0, 1.0, -1.0)
    s = tl.sum(sg, 0)
    p = mag * s
    tl.store(OUT + pid, p)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = _next_pow2(N)
        _prod_row_diff_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
