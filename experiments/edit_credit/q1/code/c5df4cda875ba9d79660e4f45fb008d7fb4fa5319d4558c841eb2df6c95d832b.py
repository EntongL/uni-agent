import torch
import triton
import triton.language as tl


@triton.jit
def _remexpm1_kernel(X, Y, DIVISOR, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = tl.math.floor(x / DIVISOR)
    xr = x - q * DIVISOR
    xr = tl.where(xr < 0, xr + DIVISOR, xr)
    y = tl.math.exp(xr) - 1.0
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, base):
        super().__init__()
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        y = torch.empty_like(x)
        _remexpm1_kernel[grid](x, y, float(self.divisor), N, BLOCK_SIZE=BLOCK_SIZE)
        return y
