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
    # torch.fmod(a, b) = a - b * trunc(a / b)
    q = tl.math.trunc(c / factor)
    result = c - factor * q
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _cos_fmod_kernel[grid](x, out, n, self.factor, BLOCK=block)
        return out
