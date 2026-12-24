import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Out, DIVISOR, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.rsqrt(x)
    result = y - DIVISOR * tl.floor(y / DIVISOR)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, 128),)
        _rsqrt_remainder_kernel[grid](x, out, self.divisor, n, BLOCK=128)
        return out
