import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(X, Out, N, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.cos(x)
    # fmod(c, factor) = c - factor * trunc(c / factor)
    # trunc via floor, adjusting for the negative case
    ratio = c / factor
    t = tl.floor(ratio)
    t = tl.where(ratio < 0, t + 1, t)
    y = c - factor * t
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _cos_fmod_kernel[grid](x, out, n, self.factor, BLOCK=1024)
        return out
