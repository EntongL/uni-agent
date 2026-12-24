import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # GELU (erf form) in float32, matching nn.GELU default
    sqrt_half = 0.7071067811865476
    y = 0.5 * x * (1.0 + tl.math.erf(x * sqrt_half))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        gelu_out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _gelu_kernel[grid](x, gelu_out, n, BLOCK=block)
        return torch.fmod(gelu_out, self.mod)
