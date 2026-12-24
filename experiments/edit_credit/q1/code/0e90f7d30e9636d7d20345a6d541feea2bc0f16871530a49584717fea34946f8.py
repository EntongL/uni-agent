import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_floored_kernel(X, OUT, N, DIVIDEND, DIVISOR, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    xdiv = x / DIVIDEND
    # floored quotient -> matches torch.remainder (C-style, sign of dividend)
    q = tl.floor(xdiv)
    rem = x - q * DIVIDEND

    # rsqrt(rem) = 1 / sqrt(rem); guard non-positive values like torch.rsqrt
    sqrtv = tl.sqrt(tl.maximum(rem, 0.0))
    y = tl.where(sqrtv > 0.0, 1.0 / sqrtv, float("inf"))
    y = tl.where(x < 0.0, float("-inf"), y)

    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rsqrt_floored_kernel[grid](
            x, out, N,
            float(self.dividend), float(self.divisor),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
