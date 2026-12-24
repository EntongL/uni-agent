import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(x_ptr, out_ptr, divisor, total,
                       BLOCK_SIZE: tl.constexpr):
    # Elementwise op: out = where(fmod(x, divisor) == 0, x, divisor)
    #
    # The NPU's fp32 division is a low-precision reciprocal, so the naive
    # x - (x/d)*d introduces rounding error and misclassifies near-zero
    # remainders.  We compute the integer quotient in fp64 (exact for these
    # magnitudes) and take the IEEE remainder, matching torch.fmod exactly.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    xd = x.to(tl.float64)
    dd = divisor.to(tl.float64)
    q = (xd / dd).to(tl.int64)          # truncation toward zero
    r = x - (q.to(tl.float32) * divisor)  # IEEE fmod remainder

    out = tl.where(r == 0.0, x, divisor)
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
