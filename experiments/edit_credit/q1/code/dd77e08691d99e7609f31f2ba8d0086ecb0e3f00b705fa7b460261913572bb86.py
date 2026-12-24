import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(X, Out, Mod, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # GELU (erf form); compute exp via exp2 for higher precision
    sqrt_half = 0.7071067811865476
    LOG2E = 1.4426950408889634
    ax = tl.abs(x * sqrt_half)
    # erf via A&S 7.1.26
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
            - 0.284496736) * t + 0.254829592
    expneg = tl.math.exp2(-(ax * ax) * LOG2E)
    erf = tl.where(x < 0, -1.0, 1.0) * (1.0 - poly * t * expneg)
    y = 0.5 * x * (1.0 + erf)
    # fmod via trunc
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
