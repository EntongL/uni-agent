import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gelu_silu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)

    # --- GELU (exact): 0.5 * x * (1 + erf(x / sqrt(2))) ---
    # Compute erf via Abramowitz & Stegun / Cody-style tanh-based erf.
    # Use the well-known identity: erf(z) = 1 - erfc(z), implemented with a
    # high-accuracy rational-free polynomial approximation (Numerical Recipes /
    # Abramowitz-Stegun 7.1.26 has ~1.5e-7 abs error; sufficient for fp32).
    sqrt2_r = 0.70710678118654752440  # 1/sqrt(2)
    zx = x * sqrt2_r
    azx = tl.abs(zx)
    # sign for odd-symmetry reconstruction handled by tl.where below
    signx = tl.where(zx < 0, -1.0, 1.0)

    # |x| based polynomial for erf (max rel err small in fp32 for our range)
    t = 1.0 / (1.0 + 0.3275911 * azx)
    # A&S 7.1.26 polynomial in t
    y = 1.0 - (
        (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
           - 0.284496336) * t + 0.254829592) * t
    ) * t * tl.exp(-azx * azx)
    # y is in [0,1]; erf(zx) = sign(x) * y
    erf_zx = signx * y

    gelu = 0.5 * x * (1.0 + erf_zx)

    # --- SiLU: x * sigmoid(x) = x / (1 + exp(-x)) ---
    neg_exp = tl.exp(-x)
    silu = x / (1.0 + neg_exp)

    out = gelu + silu
    tl.store(Y + offsets, out, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
