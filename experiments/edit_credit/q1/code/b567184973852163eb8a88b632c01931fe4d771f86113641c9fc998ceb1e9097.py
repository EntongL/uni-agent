import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_acc(z):
    # A&S / Numerical-Recipes style high-accuracy erf in the given precision.
    # Use the complementary relationship and a rational approx for the whole range.
    # Here we rely on elementwise ops only (vectorizable).
    sign_z = tl.where(z < 0, -1.0, 1.0)
    az = tl.abs(z)
    # Winitzki-style not accurate enough; use Abramowitz-Stegun 7.1.26 (1e-7) improved.
    t = 1.0 / (1.0 + 0.3275911 * az)
    y = 1.0 - (
        (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
           - 0.284496336) * t + 0.254829592) * t
    ) * t * tl.math.exp(-(az * az))
    return sign_z * y


@triton.jit
def _leaky_relu_gelu_kernel(X_ptr, OUT_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)

    # LeakyReLU with default negative_slope=0.01
    lr = tl.where(x > 0, x, 0.01 * x).to(tl.float64)

    # GELU exact (erf-based) computed in fp64 for accuracy: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt_2 = tl.sqrt(tl.full((), 2.0, tl.float64))
    erf_x = _erf_acc(lr / sqrt_2)
    gelu = (0.5 * lr * (1.0 + erf_x)).to(tl.float32)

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
