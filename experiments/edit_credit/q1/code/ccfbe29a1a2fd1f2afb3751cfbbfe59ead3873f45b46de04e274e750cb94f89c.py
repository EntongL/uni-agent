import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(X, Out, n_elements, d, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # floor(x / d) * d is exact for small positive integer d and moderate x
    r = x - tl.floor(x / d) * d
    # r in [0, d) with r >= 0, matches torch.remainder for positive divisor
    y = tl.rsqrt(r)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = float(dividend)
        self.divisor = float(divisor)

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](x, out, n, self.dividend, BLOCK_SIZE=BLOCK_SIZE)
        return out
