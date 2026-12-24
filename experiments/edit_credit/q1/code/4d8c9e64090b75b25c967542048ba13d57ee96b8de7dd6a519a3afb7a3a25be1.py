import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_erf_part(az):
    # Abramowitz & Stegun 7.1.26 polynomial for (1 - erf), accurate ~1.5e-7.
    # Computes P(t)*t where t = 1/(1 + 0.3275911*az); returns the small tail (1-erf(az))/... form.
    t = 1.0 / (1.0 + 0.3275911 * az)
    p1 = 1.061405429 * t - 1.453152027
    p2 = p1 * t + 1.421413741
    p3 = p2 * t - 0.284496336
    p4 = p3 * t + 0.254829592
    poly = p4 * t  # equals (((((c5 t + c4) t + c3) t + c2) t + c1) t)
    return poly * t * tl.math.exp(-(az * az))


@triton.jit
def _erf_as(z):
    sign_z = tl.where(z < 0, -1.0, 1.0)
    az = tl.abs(z)
    tail = _gelu_erf_part(az)  # this equals (1 - erf(az)) approx via A&S
    erf_val = 1.0 - tail
    # A&S 7.1.26: erf(x) ~= sign * (1 - (((((c5 t + c4)t + c3)t + c2)t + c1)t) * exp(-x^2)), t=1/(1+p x)
    return sign_z * erf_val


@triton.jit
def _leaky_relu_gelu_kernel(X_ptr, OUT_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)

    # LeakyReLU with default negative_slope=0.01
    lr = tl.where(x > 0, x, 0.01 * x)

    # GELU exact (erf-based): 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865476
    erf_x = _erf_as(lr * inv_sqrt2)
    gelu = 0.5 * lr * (1.0 + erf_x)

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
