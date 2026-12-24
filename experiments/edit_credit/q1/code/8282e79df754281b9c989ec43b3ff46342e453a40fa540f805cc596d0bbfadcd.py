import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(X, Out, N, MOD, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = tl.sqrt(2.0)
    gelu = 0.5 * x * (1.0 + tl.erf(x / sqrt2))
    # fmod: gelu - mod * trunc(gelu / mod)
    y = gelu - MOD * tl.trunc(gelu / MOD)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _gelu_fmod_kernel[grid](x, out, n, self.mod, BLOCK=block)
        return out
