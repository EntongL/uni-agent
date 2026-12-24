import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_cos_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    s = tl.sin(x)
    y = tl.cos(s)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _sin_cos_kernel[(1,)](x, out, n, BLOCK=8192)
        return out
