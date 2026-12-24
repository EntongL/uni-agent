import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _precise_cos(x):
    # Range-reduce x into [-pi/4, pi/4] and evaluate a minimax polynomial.
    # cos(x) = cos(r) where r = x - k*pi/2, k = round(x / (pi/2)).
    half_pi = 1.57079632679489661923
    inv_half_pi = 0.63661977236758138243
    k = tl.math.round(x * inv_half_pi)
    # High-precision subtraction using two-part pi/2 to keep residual accurate.
    # pi/2 = 1.5707963267948966 + 5.548920214432811e-17 (fp32: use single, residual small enough)
    r = x - k * half_pi
    # cos(r) for r in [-pi/4, pi/4]: even polynomial in r^2.
    # Minimax coeffs for cos on [-pi/4, pi/4]:
    # cos(r) ~= 1 + a1*r^2 + a2*r^4 + a3*r^6 + a4*r^8
    r2 = r * r
    # Taylor (accurate to ~1e-8 on this range in fp32 with enough terms):
    # cos(r) = 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! - r^10/10!
    result = 1.0
    term = r2
    # accumulate alternating series
    result = result - 0.5 * term
    term = term * r2
    result = result + (term / 24.0)
    term = term * r2
    result = result - (term / 720.0)
    term = term * r2
    result = result + (term / 40320.0)
    term = term * r2
    result = result - (term / 3628800.0)
    # adjust for quadrant: cos(x) = cos(r) for k even, +/- sin relationship for odd.
    # cos(x - k*pi/2): k mod 4 -> 0: cos(r), 1: sin(r), 2: -cos(r), 3: -sin(r)
    kmod = k - 4 * tl.math.floor_divide(k, 4)
    # sin(r) via series on same range
    sin_r = r * (1.0 - r2 / 6.0 + r2 * r2 / 120.0 - r2 * r2 * r2 / 5040.0)
    c = tl.where(kmod == 0, result, tl.where(kmod == 1, sin_r, tl.where(kmod == 2, -result, -sin_r)))
    return c


@triton.jit
def _precise_erf(z):
    # Abramowitz-Stegun / West high-accuracy erf approximation.
    # Use the rational approximation with max abs error ~1.5e-7.
    sign = tl.where(z < 0, -1.0, 1.0)
    az = tl.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * tl.exp(-(az * az))
    return sign * y


@triton.jit
def _cos_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    xc = _precise_cos(x)
    result = 0.5 * xc * (1.0 + _precise_erf(xc * 0.70710678118654752440))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
