import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(X, Out, Mod, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float64)
    # GELU (erf form) in float64 for full precision
    sqrt_half = 0.7071067811865476
    y = 0.5 * x * (1.0 + tl.math.erf(x * sqrt_half))
    # fmod via trunc
    mod64 = Mod.to(tl.float64)
    q = y / mod64
    q_trunc = tl.where(q >= 0, tl.floor(q), -tl.floor(-q))
    z = y - mod64 * q_trunc
    tl.store(Out + offs, z.to(tl.float32), mask=mask)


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
