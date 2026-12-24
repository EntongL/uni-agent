import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_asu(x):
    # Abramowitz & Stegun 7.1.26 approximation, accurate to ~1.5e-7
    # Works elementwise on tensors; preserves sign.
    save_sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496338
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    t = 1.0 / (1.0 + p * ax)
    poly = (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t
    erf_ax = 1.0 - poly * tl.exp(-ax * ax)
    return save_sign * erf_ax


@triton.jit
def _leakyrelu_gelu_kernel(X, OUT, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # LeakyReLU with negative_slope=0.01 (default nn.LeakyReLU)
    lr = tl.where(x > 0, x, 0.01 * x)
    # GELU exact (default F.gelu approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865476  # 1/sqrt(2)
    erf_val = _erf_asu(lr * inv_sqrt2)
    gelu = 0.5 * lr * (1.0 + erf_val)
    tl.store(OUT + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leakyrelu_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
