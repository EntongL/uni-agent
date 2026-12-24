import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(X, Y, D, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)

    # x = torch.remainder(x, D); D>0, so x % D in [0, D)
    q = tl.floor(x / D)
    rem = x - q * D
    r = tl.maximum(rem, 1e-30)

    y = tl.rsqrt(r)
    r2 = r * r
    for _ in tl.static_range(3):
        y = (1.5 - 0.5 * r2 * y * y) * y
    tl.store(Y + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        y = torch.empty_like(x)
        D = int(self.dividend)
        BLOCK_SIZE = 1024
        grid = (x.numel() // BLOCK_SIZE,)
        _remainder_rsqrt_kernel[grid](x, y, D, BLOCK_SIZE=BLOCK_SIZE)
        return y
