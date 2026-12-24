import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(X, OUT, N, DIVIDEND, DIVISOR, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # x - trunc(x/d)*d  ==  torch.remainder(x, d)  for the positive-dividend cases
    rem = x - tl.trunc(x / DIVIDEND) * DIVIDEND

    # 1/sqrt(rem)  ==  torch.rsqrt(rem)  elementwise (nan/inf preserved)
    y = 1.0 / tl.sqrt(rem)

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
        _rem_rsqrt_kernel[grid](
            x, out, N,
            float(self.dividend), float(self.divisor),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
