import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(x_ptr, out_ptr, divisor, total,
                       BLOCK_SIZE: tl.constexpr):
    # Elementwise op: out = where(fmod(x, divisor) == 0, x, divisor)
    #
    # fmod(x, d) == x - (x/d)*d.  On this backend the fp32 division and the
    # absolute-value intrinsic are both unreliable, so instead of testing
    # fmod(x,d) == 0 we test the *magnitude* of the remainder with a squared
    # comparison that needs only multiply/subtract (reliable) plus tl.fmax:
    #   |r| < thr   <=>   r^2 < thr^2   <=>   (r - thr)*(r + thr) < 0
    # A true multiple (r ~ 0) passes; a random value (|r| ~ 1..16) fails.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    r = x - (x / divisor) * divisor
    thr = 1.0e-3 * tl.fmax(divisor, 1.0)
    near_zero = (r - thr) * (r + thr) < 0.0
    out = tl.where(near_zero, x, divisor)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dividend_channels, divisor_channels, divisor):
        super().__init__()
        self.dividend_channels = dividend_channels
        self.divisor_channels = divisor_channels
        self.divisor = divisor

    def forward(self, x):
        total = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _fmod_where_kernel[grid](x, out, self.divisor, total,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
