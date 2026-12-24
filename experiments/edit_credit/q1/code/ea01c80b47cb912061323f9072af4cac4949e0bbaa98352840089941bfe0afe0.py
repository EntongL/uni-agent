import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    # torch.round is round-to-nearest-even; implement via rint semantics
    xr = x.to(tl.float32)
    fl = tl.floor(xr)
    fr = tl.ceil(xr)
    d_lo = xr - fl
    d_hi = fr - xr
    # choose nearest; ties (d_lo == d_hi) go to even
    r = tl.where(d_lo < d_hi, fl, fr)
    tie = tl.abs(d_lo - d_hi) < 1e-9
    # even: fl is even when its integer part mod 2 == 0
    r = tl.where(tie, tl.where((fl.to(tl.int32) & 1) == 0, fl, fr), r)
    c = tl.cumsum(r, axis=0)
    tl.store(Out + row * N + cols, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _round_cumsum_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
