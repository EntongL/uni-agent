import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(X, Y, N, dividend, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xr = x - tl.floor(x / dividend) * dividend
    y = tl.math.rsqrt(xr)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x, out, N, float(self.dividend), BLOCK_SIZE=BLOCK_SIZE)
        return out
