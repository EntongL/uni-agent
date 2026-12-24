import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(X, Out, M, N, BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in range(0, M, BLOCK_M):
        rows = start + tl.arange(0, BLOCK_M)
        mask = rows < M
        x = tl.load(X + rows * N + col, mask=mask, other=0.0)
        xr = x.to(tl.float32)
        fl = tl.floor(xr)
        fr = tl.ceil(xr)
        d_lo = xr - fl
        d_hi = fr - xr
        r = tl.where(d_lo < d_hi, fl, fr)
        tie = tl.abs(d_lo - d_hi) < 1e-9
        r = tl.where(tie, tl.where((fl.to(tl.int32) & 1) == 0, fl, fr), r)
        acc += r
        tl.store(Out + rows * N + col, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = triton.next_power_of_2(M)
        _round_cumsum_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
        return out
