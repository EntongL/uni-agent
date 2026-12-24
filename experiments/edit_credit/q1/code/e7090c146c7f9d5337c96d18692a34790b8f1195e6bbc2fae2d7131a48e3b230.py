import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(X, Y, D, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)

    xd = x.to(tl.float64)
    dd = tl.full((), D, tl.float64)
    rem = tl.fmod(xd, dd)
    # rem is in (-|d|, |d|); torch.remainder shifts it to [0, d) for positive d
    rem = tl.fmod(rem + dd, dd)
    r = rem.to(tl.float32)
    r = tl.maximum(r, 1e-30)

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
