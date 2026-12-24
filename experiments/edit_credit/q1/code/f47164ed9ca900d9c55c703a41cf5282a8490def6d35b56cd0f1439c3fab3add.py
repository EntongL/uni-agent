import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_pow_kernel(X, W, Out, N, exponent, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + offs, mask=mask)
    y = tl.abs(x + w)
    y = tl.math.pow(y, exponent)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent):
        super().__init__()
        self.input_tensor = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _abs_pow_kernel[grid](
            x, self.input_tensor, out, n, self.exponent, BLOCK=block,
        )
        return out
