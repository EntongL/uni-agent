import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # Abramowitz & Stegun 7.1.26, max abs error ~1.5e-7
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496736) * t + 0.254829592) * t * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _gelu_fmod_kernel(X, Out, Mod, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # GELU (erf form)
    sqrt_half = 0.7071067811865476
    y = 0.5 * x * (1.0 + _erf_approx(x * sqrt_half))
    # fmod via trunc: trunc(v) = floor(v) if v>=0 else -floor(-v)
    q = y / Mod
    q_trunc = tl.where(q >= 0, tl.floor(q), -tl.floor(-q))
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
