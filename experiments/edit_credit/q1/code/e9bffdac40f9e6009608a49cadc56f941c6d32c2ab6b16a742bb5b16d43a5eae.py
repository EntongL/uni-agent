import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(X, Y, N, D, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(X + offs, mask=mask, other=0.0).to(tl.float64)
    xt = tl.where(xf < 0.0, tl.floor(xf + 0.5) - 0.5, tl.floor(xf) + 0.5)
    xt = xt - tl.where(xf < 0.0, 1.0, 0.0)
    t = xt * 8388608.0 + (xf - xt)
    k = t // D
    rem = t - k * D
    if rem < 0:
        rem = rem + D
    r = tl.maximum(rem, 1e-30)
    out = tl.rsqrt(r).to(tl.float32)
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
