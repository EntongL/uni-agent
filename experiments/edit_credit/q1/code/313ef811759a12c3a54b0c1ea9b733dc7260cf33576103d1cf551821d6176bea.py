import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr, L: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N + offs
    a = tl.load(X1 + base, mask=mask, other=0.0)
    b = tl.load(X2 + base, mask=mask, other=0.0)
    d = a - b
    d = tl.where(mask, d, 1.0)  # masked lanes are the multiplicative identity

    # Exact IEEE-multiply tree: at level j fold the width by 2, multiplying
    # each adjacent pair (lo * hi). tl.split on a last axis of size 2 gives
    # the two halves, so reshape to (BLOCK_SIZE >> (j+1), 2) then split.
    p = d
    for j in tl.static_range(L):
        H = BLOCK_SIZE >> (j + 1)
        pr = tl.reshape(p, (H, 2))
        lo, hi = tl.split(pr)  # each (H,)
        p = lo * hi  # exact multiply, width now H

    # p is now scalar-shaped (width 1). Extract to a scalar.
    out = tl.sum(tl.where(tl.arange(0, 1) == 0, p, 0.0), axis=0)
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        L = BLOCK_SIZE.bit_length() - 1
        _prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE, L=L)
        return out
