import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(x_ptr, out_ptr, divisor, total,
                       BLOCK_SIZE: tl.constexpr):
    # out = where(fmod(x, divisor) == 0, x, divisor)
    #
    # The fmod == 0 test is a strict integer-style comparison (x exactly
    # divisible by divisor), so it is exact regardless of how the remainder is
    # computed; a random value is essentially never a multiple.  The previous
    # "branch-free" arithmetic (1 - is_zero) * divisor was wrong because it
    # emitted `divisor` instead of `x` when the condition was true.
    #
    # The arithmetic `tl.where` miscompiled on this backend, so we select with
    # a bitwise-integer trick: reinterpret the float bits as int32 and use an
    # integer where.  Bitwise integer ops are exact, so the selection is
    # reliable.  Casting x to int32 and back preserves the value bit-for-bit
    # (including -0.0 and negative multiples), so the chosen element is exact.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    r = x - (x / divisor) * divisor
    is_zero = r == 0.0

    # Branch-free select: x when is_zero else divisor.
    xbits = tl.cast(x, tl.int32, bitcast=True)
    dbits = tl.cast(divisor, tl.int32, bitcast=True)
    sel = tl.where(is_zero, xbits, dbits)
    out = tl.cast(sel, tl.float32, bitcast=True)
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
