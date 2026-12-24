import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.round = round-half-to-even (banker's rounding)
    # Use the standard trick: floor(x + 0.5) for positive, ceil(x - 0.5) for negative
    # then fix up the tie-to-even cases
    flr = tl.floor(x)
    fr = x - flr  # fractional part in [0, 1)
    # For positive: round up if frac > 0.5, round down if frac < 0.5
    # For negative: round down if frac > 0.5, round up if frac < 0.5
    # Tie case (frac == 0.5): round to even integer
    r_up = flr + 1.0
    r_dn = flr
    # For positive numbers (x >= 0), frac in [0,1)
    # round to nearest: if frac > 0.5 -> up, frac < 0.5 -> down
    # For negative numbers (x < 0), frac in [0,1)
    # the "up" direction (away from zero) is down (more negative)
    # r_up = flr + 1 is toward +inf, r_dn = flr is toward -inf
    # For x >= 0: closer to r_dn if frac < 0.5, closer to r_up if frac > 0.5
    # For x < 0: frac = x - floor(x), e.g. x=-2.3, flr=-3, frac=0.7
    #   r_dn=-3, r_up=-2. |x - r_dn|=0.7, |x - r_up|=0.3 -> closer to r_up
    # So for x < 0: closer to r_up if frac > 0.5, closer to r_dn if frac < 0.5
    # Same rule actually! frac > 0.5 -> r_up, frac < 0.5 -> r_dn
    y = tl.where(fr > 0.5, r_up, r_dn)
    # Handle tie case: fr == 0.5 exactly
    # Round to even: if flr is even, keep flr; if flr is odd, go to r_up
    tie = (fr == 0.5)
    # flr is even if floor(flr/2)*2 == flr, i.e. flr % 2 == 0
    # For negative flr, we need to be careful. Use: even if (flr // 2) * 2 == flr
    # Simpler: flr is even if (flr & 1) == 0 in integer sense
    # Convert to int64 for the check
    flr_i = tl.cast(flr, tl.int64)
    is_even = (flr_i % 2 == 0)
    y_tie = tl.where(is_even, flr, r_up)
    y = tl.where(tie, y_tie, y)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _round_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
