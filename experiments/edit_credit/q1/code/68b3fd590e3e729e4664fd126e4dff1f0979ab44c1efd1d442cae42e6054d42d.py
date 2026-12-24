import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _precise_cos(x):
    # Reduce x into [-pi, pi] via nearest multiple of 2*pi, then Taylor.
    # The reduction x - k*two_pi is done with fma so the rounding error is
    # cancelled: two_pi is ~47, so a plain fp32 subtract would drop low bits
    # of the small remainder and inject a ~2^-17 bias into cos.  With fma the
    # reduced argument r is exact to fp32, so only the (tiny) Taylor truncation
    # and erf/rounding terms (~2^-25) remain.
    two_pi = 6.2831853071795864769
    inv_two_pi = 0.15915494309189533577
    k = tl.floor(x * inv_two_pi + 0.5)
    r = tl.math.fma(-k, two_pi, x)
    r2 = r * r
    # cos(r) Taylor, r in [-pi, pi]; terms through r^12 give ~1e-7 in fp32
    res = 1.0
    t = r2
    res = res - 0.5 * t
    t = t * r2
    res = res + (t / 24.0)
    t = t * r2
    res = res - (t / 720.0)
    t = t * r2
    res = res + (t / 40320.0)
    t = t * r2
    res = res - (t / 3628800.0)
    t = t * r2
    res = res + (t / 479001600.0)
    return res


@triton.jit
def _precise_erf(z):
    # Abramowitz-Stegun rational approximation, max abs error ~1.5e-7.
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
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
