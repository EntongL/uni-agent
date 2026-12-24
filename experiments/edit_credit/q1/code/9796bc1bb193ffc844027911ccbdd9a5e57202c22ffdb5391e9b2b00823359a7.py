import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(X, Out, Factor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.cos(x)
    r = tl.fmod(c, Factor)
    tl.store(Out + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _cos_fmod_kernel[grid](x, out, self.factor, n, BLOCK=block)
        return out
