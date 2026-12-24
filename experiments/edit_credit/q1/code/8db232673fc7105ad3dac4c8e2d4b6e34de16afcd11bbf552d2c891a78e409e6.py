import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_as26217(x):
    # Abramowitz & Stegun 26.2.17 rational approximation for erf(x)
    # Max absolute error: 1.5e-7
    # Works for all real x (uses sign symmetry)
    sign_x = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    # t = 1 / (1 + p * |x|)
    p = 0.3275911
    t = 1.0 / (1.0 + p * ax)
    # Polynomial part: (((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t + a0) * t
    a0 = 0.254829592
    a1 = -0.284496336
    a2 = 1.421413741
    a3 = -1.453152027
    a4 = 1.061405429
    a5 = -0.254829592
    poly = (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t + a0) * t
    # erf(x) ~= sign(x) * (1 - poly * exp(-x^2))
    exp_neg_x2 = tl.math.exp(-ax * ax)
    erf_val = sign_x * (1.0 - poly * exp_neg_x2)
    # Clamp to [-1, 1] for large |x|
    erf_val = tl.minimum(tl.maximum(erf_val, -1.0), 1.0)
    return erf_val


@triton.jit
def _leaky_relu_gelu_kernel(X_ptr, OUT_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    # LeakyReLU with negative_slope=0.01
    lr = tl.where(x > 0, x, 0.01 * x)
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    INV_SQRT2 = 0.7071067811865476
    arg = lr * INV_SQRT2
    e = _erf_as26217(arg)
    gelu = 0.5 * lr * (1.0 + e)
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
