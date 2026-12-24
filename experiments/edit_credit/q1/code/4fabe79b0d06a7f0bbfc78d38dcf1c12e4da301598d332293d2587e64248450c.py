import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(X, Out, Mod, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # GELU (tanh approximation)
    c = 0.7978845608028654
    sqrt2_over_pi = 0.7978845608028654
    inner = c * (x + sqrt2_over_pi * x * x * x)
    t = tl.exp(2.0 * inner)
    gelu = 0.5 * x * (1.0 + t / (1.0 + t))
    # fmod
    q = tl.floor(gelu / Mod)
    result = gelu - q * Mod
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _gelu_fmod_kernel[grid](x, out, self.mod, n, BLOCK=block)
        return out
