import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(X, Y, N, D, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    xb = x.to(tl.int32, bitcast=True)
    sign = (xb >> 31) & 1
    mant = (xb & 0x7FFFFF) + 0x800000
    exp = ((xb >> 23) & 0xFF) - 127
    neg = (sign & 1) == 1
    if exp >= 23:
        t = ((mant - 0x800000) << (exp - 23)) + (sign * 2147483648)
    else:
        t = (mant << exp) + (sign * 2147483648)
    if neg:
        t = -t
    k = t // D
    m = t - k * D
    if m < 0:
        m = m + D
    r = (m + k * D * 11930464.77322425293).to(tl.float32)
    r = tl.maximum(r, 1e-30)
    out = tl.rsqrt(r)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        D = int(self.dividend)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](x, y, N, D, BLOCK_SIZE=BLOCK_SIZE)
        return y
