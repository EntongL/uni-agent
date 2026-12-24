import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Y, n, DIV, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    r = tl.rsqrt(x)
    # remainder = r - div * floor(r / div), div > 0
    q = tl.floor(r / DIV)
    res = r - DIV * q
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, y, n, float(self.divisor), BLOCK_SIZE)
        return y
