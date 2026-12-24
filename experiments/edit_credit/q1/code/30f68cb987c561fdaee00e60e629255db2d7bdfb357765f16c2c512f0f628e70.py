import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(X, Y, N, D, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(X + offs, mask=mask, other=0.0).to(tl.float64)
    d = D.to(tl.float64)
    q = tl.floor(xf / d)
    r = xf - d * q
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
        D = float(self.dividend)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](x, y, N, D, BLOCK_SIZE=BLOCK_SIZE)
        return y
