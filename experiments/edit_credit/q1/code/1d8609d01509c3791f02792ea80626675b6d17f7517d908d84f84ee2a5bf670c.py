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
    # GELU (erf form) in float32, matching nn.GELU default
    sqrt_half = 0.7071067811865476
    y = 0.5 * x * (1.0 + tl.math.erf(x * sqrt_half))
    # fmod(y, mod) == y - mod * trunc(y / mod)
    q = y / Mod
    q_trunc = tl.math.trunc(q)
    z = y - Mod * q_trunc
    tl.store(Out + offs, z, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _gelu_fmod_kernel[grid](x, out, self.mod, n, BLOCK=block)
        return out
