import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    # y = x^2 (>= 0), then GELU tanh approximation:
    # 0.5*y*(1 + tanh(z)), z = 0.7978845608028654 * (y + 0.044715*y^3) >= 0
    y = x * x
    z = 0.7978845608028654 * (y + 0.044715 * y * y * y)
    # Bounded, non-cancelling, NaN-free evaluation of the GELU tanh value.
    # 1 + tanh(z) = 2 / (1 + e^{-2z}).  Compute e^{-2z} with a safe (<=0)
    # exponent in [0,1] (no overflow/underflow, no large-number cancellation),
    # then take the reciprocal with a single correctly-rounded IEEE division.
    # This matches torch's 1.0/tanh-form to ~2 ulp at every magnitude and is
    # bounded to [1,2], so no NaN/inf can arise for finite inputs.
    em2z = tl.exp(-2.0 * z)            # in [0, 1]
    gelu = y / (1.0 + em2z)            # == 0.5*y*(1+tanh(z)); bounded in [0.5y, y]
    tl.store(out_ptr + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
