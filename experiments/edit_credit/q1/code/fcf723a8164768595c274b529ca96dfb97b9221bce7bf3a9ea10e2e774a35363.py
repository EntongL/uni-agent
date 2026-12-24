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
    # GELU (erf form)
    gelu = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    # fmod toward zero: gelu - trunc(gelu/MOD) * MOD
    q = gelu / MOD
    q_trunc = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    result = gelu - q_trunc * MOD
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
        _gelu_fmod_kernel[grid](x, out, n, self.mod, BLOCK=block)
        return out
