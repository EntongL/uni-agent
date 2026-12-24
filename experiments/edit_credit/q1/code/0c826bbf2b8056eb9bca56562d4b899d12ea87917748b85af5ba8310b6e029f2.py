import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_multiply_kernel(X, Out, N, multiplier, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    y = s * multiplier
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _sign_multiply_kernel[grid](
            x, out, n, self.multiplier, BLOCK=block
        )
        return out
