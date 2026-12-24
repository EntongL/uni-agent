import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_multiply_kernel(X, Out, multiplier, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    tl.store(Out + offs, s * multiplier, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _sign_multiply_kernel[grid](x, out, self.multiplier, n, BLOCK=BLOCK)
        return out
