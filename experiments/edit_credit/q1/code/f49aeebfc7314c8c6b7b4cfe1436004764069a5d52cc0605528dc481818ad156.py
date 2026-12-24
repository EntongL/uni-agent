import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _round_to_multiple_kernel(x_ptr, divisor, total, BLOCK: tl.constexpr):
    # Round every element of x to the nearest multiple of divisor using the
    # same rule as torch.round (round-to-nearest, ties to even).  The kernel
    # owns the full rounding computation: split into the integer part, the
    # fractional part and the sign, decide the carry for both the "above half"
    # and the "exactly half (tie)" cases, then reconstruct the result.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    off = pid * BLOCK
    while off < total:
        offs = off + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask)

        t = x / divisor
        f = tl.floor(t)
        frac = t - f
        sgn = tl.where(x < 0, -1.0, 1.0)
        mag = tl.abs(frac)

        # carry when the magnitude of the fractional part exceeds 0.5
        above = (mag > 0.5)
        # tie: magnitude is exactly 0.5 -> round to the even integer part
        tie = (mag == 0.5)
        even = (f - tl.floor(f / 2.0) * 2.0) == 0.0
        carry_tie = tl.where(tie, tl.where(even, 0.0, 1.0), 0.0)

        carry = tl.where(above, 1.0, 0.0) + carry_tie
        r = f + sgn * carry

        y = r * divisor
        tl.store(x_ptr + offs, y, mask=mask)

        off += nprog * BLOCK


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        x = F.pad(x, self.pad_width)
        x = x.contiguous()
        total = x.numel()
        BLOCK = 1024
        grid = (256,)
        _round_to_multiple_kernel[grid](x, self.rounding_divisor, total, BLOCK=BLOCK)
        return x
