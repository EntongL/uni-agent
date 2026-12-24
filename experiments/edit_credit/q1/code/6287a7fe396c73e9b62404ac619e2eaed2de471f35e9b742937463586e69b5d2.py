import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(X, Out, N, W, BLOCK_N: tl.constexpr):
    # One program per column (W). Each program loads the whole column of N rows,
    # rounds (banker's rounding, matching torch.round), and computes an
    # inclusive cumsum along the row (dim=0) axis.
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    mask = rows < N
    vals = tl.load(X + rows * W + col, mask=mask, other=0.0)
    # torch.round = round-half-to-even
    fl = tl.floor(vals)
    frac = vals - fl
    r = tl.where(
        frac > 0.5, fl + 1.0,
        tl.where(
            frac < 0.5, fl,
            tl.where(fl % 2 == 0, fl, fl + 1.0),
        ),
    )
    out = tl.cumsum(r, axis=0)
    tl.store(Out + rows * W + col, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _round_cumsum_kernel[(W,)](
            x, out, N, W,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
