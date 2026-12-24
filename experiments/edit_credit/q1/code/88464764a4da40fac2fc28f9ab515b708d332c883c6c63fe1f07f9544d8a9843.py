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
    # GELU exact form: 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865475
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * inv_sqrt2))
    # fmod: y = a - b * floor(a / b)
    y = gelu - mod * tl.math.floor(gelu / mod)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, 256),)
        _gelu_fmod_kernel[grid](x, out, n, self.mod, BLOCK=256)
        return out
