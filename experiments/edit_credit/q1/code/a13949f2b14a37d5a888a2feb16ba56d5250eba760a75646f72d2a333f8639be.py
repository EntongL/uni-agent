import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    # y = x^2 (>= 0), then exact GELU: 0.5*y*(1+erf(y/sqrt(2)))
    y = x * x
    sqrt_half = 0.7071067811865476
    z = y * sqrt_half  # >= 0
    # erf(z) via Abramowitz & Stegun 7.1.26, |err| < 1.5e-7
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = ((((0.254829592 * t - 0.284496336) * t + 1.421413741) * t
             - 1.453152027) * t + 1.061405429) * t
    erfz = 1.0 - poly * tl.exp(-z * z)
    gelu = 0.5 * y * (1.0 + erfz)
    tl.store(out_ptr + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
