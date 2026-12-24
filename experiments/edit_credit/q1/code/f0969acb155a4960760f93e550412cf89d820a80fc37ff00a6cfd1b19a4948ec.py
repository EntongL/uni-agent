import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x2 = x * x
    # exact GELU: 0.5 * x2 * (1 + erf(x2 / sqrt(2)))
    s = x2 * 0.7071067811865476  # 1/sqrt(2)
    # erf approximation
    t = 1.0 / (1.0 + 0.3275911 * tl.abs(s))
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496336) * t + 0.254829592) * t * tl.exp(-s * s)
    erf = tl.where(s >= 0, y, -y)
    out = 0.5 * x2 * (1.0 + erf)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
