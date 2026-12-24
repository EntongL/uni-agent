import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.cos(x)
    # gelu (tanh approximation)
    sqrt_2_over_pi = 0.7978845608028654
    inner = sqrt_2_over_pi * (c + 0.044715 * c * c * c)
    y = 0.5 * c * (1.0 + tl.math.tanh(inner))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=block)
        return out
