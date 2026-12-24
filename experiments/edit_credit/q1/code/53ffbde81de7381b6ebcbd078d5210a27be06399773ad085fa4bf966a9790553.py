import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_fp32(z):
    # Abramowitz & Stegun 7.1.26 polynomial erf, fp32, verified to ~5e-7 vs libm on [-4.5,4.5].
    sign = tl.where(z < 0, -1.0, 1.0)
    az = tl.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    p = 1.061405429 * t + -1.453152027
    p = p * t + 1.421413741
    p = p * t + -0.284496336
    p = p * t + 0.254829592
    p = p * t
    tail = p * tl.exp(-(az * az))
    er = 1.0 - tail
    return sign * er


@triton.jit
def _leaky_relu_gelu_kernel(X_ptr, OUT_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)

    # LeakyReLU default negative_slope=0.01
    lr = tl.where(x > 0, x, 0.01 * x)

    # GELU exact (erf-based): 0.5 * x * (1 + erf(x / sqrt(2)))
    z = lr * 0.7071067811865476
    e = _erf_fp32(z)
    gelu = (lr * 0.5) * (1.0 + e)

    tl.store(OUT_ptr + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
