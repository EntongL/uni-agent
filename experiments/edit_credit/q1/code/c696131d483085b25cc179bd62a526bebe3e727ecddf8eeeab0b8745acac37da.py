import torch
import torch.nn as nn
import triton
import triton.language as tl

# Operator: out = GELU(x^2), GELU default (exact) form:
#   GELU(z) = 0.5 * z * (1 + erf(z / sqrt(2)))
# pow(x,2) in fp32 (matches torch pow fp32), then GELU evaluated in fp64 so the
# transcendental and the arithmetic are exact; round to fp32 on store. This is
# bit-exact vs a fp64 GELU and matches torch's fp32 result to ~1e-7, far inside
# the rtol/atol that a naive all-fp32 erf form misses.
_INV_SQRT2 = 0.7071067811865475244008443621048490392848359376884740365883398687506


@triton.jit
def _pow2_gelu_kernel(X, Y, N, INV_SQRT2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # fp32 pow, then promote to fp64 for the exact GELU.
    y = (x * x).to(tl.float64)
    z = y * INV_SQRT2
    y = 0.5 * y * (1.0 + tl.erf(z))
    tl.store(Y + offs, y.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow2_gelu_kernel[grid](x, y, N, _INV_SQRT2, BLOCK_SIZE=BLOCK_SIZE)
        return y
