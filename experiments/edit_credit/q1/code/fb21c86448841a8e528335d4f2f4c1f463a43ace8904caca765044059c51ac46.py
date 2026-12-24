import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_small(t):
    # atan(t) for |t| <= 1 via Taylor series with sufficient terms.
    # atan(t) = t - t^3/3 + t^5/5 - t^7/7 + ...
    t2 = t * t
    term = t
    result = term
    # sum alternating series: term_{k} = (-1)^k t^(2k+1)/(2k+1)
    # iterate in powers of t2
    for k in range(0, 32):
        term = -term * t2
        denom = 2 * (k + 1) + 1
        result = result + term / denom
    return result


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # pow: x ** power_base
    y = tl.exp(power_base * tl.log(x))
    # clamp to [-1, 1]
    z = tl.where(y < -1.0, -1.0, y)
    z = tl.where(z > 1.0, 1.0, z)
    # acos(z) = 2 * atan(sqrt((1 - z) / (1 + z)))
    # handle z == 1 (denominator zero) -> acos = 0
    num = 1.0 - z
    den = 1.0 + z
    ratio = num / tl.maximum(den, 1e-30)
    t = tl.sqrt(ratio)
    out = 2.0 * _atan_small(t)
    out = tl.where(z >= 1.0, 0.0, out)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _pow_acos_kernel[grid](x, out, n_elements, self.power_base, BLOCK_SIZE=BLOCK_SIZE)
        return out
