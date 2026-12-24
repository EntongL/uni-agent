import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(X, Out, N, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # GELU (tanh approximation)
    k = 0.7978845608028654
    beta = 0.044715
    inner = k * (x + beta * x * x * x)
    gelu = 0.5 * x * (1.0 + tl.math.tanh(inner))
    # fmod: a - b * trunc(a / b); trunc toward zero
    v = gelu / mod
    q = tl.where(v >= 0, tl.math.floor(v), tl.math.ceil(v))
    out = gelu - q * mod
    tl.store(Out + offs, out, mask=mask)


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
