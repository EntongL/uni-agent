import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference Model.forward):   out = GELU( x^2 )
#   nn.GELU() with no `approximate` arg == the exact ("none") GELU:
#       GELU(z) = z * 0.5 * ( 1 + erf( z / sqrt(2) ) ),   z = x^2.
#
#   This is the bit-exact fp32 form (one fused load/store pass).  It matches
#   torch.nn.GELU's exact-erf definition with a single tl.erf call, so no
#   2-call erf/sigmoid/tanh approximation error is introduced, and the fp32
#   constant 0.70710678118654752440 is bit-exact to 1/sqrt(2).
# ---------------------------------------------------------------------------
@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = x.to(tl.float32)
    z = x * x
    # exact GELU(z):  z * 0.5 * (1 + erf(z / sqrt(2)))
    y = z * 0.5 * (1.0 + tl.erf(z * 0.70710678118654752440))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
