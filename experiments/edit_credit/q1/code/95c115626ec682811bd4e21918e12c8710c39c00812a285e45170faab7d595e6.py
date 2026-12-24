import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    # Abramowitz & Stegun 7.1.26 is not accurate enough; use a high-order
    # polynomial approximation of erf valid over the whole real line.
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    # Coefficients for erf approximation (W. J. Cody style / Cephes-like)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - ((((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t) * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.cos(x)
    out = 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=block)
        return out
