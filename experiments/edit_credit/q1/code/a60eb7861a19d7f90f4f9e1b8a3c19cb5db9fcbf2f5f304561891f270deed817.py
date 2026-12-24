import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.py):  out = hardsigmoid( Mish(x) / 2.0 )
#   Mish(x)      = x * tanh(softplus(x))
#   hardsigmoid  = clamp(0.2 * t + 0.5, 0, 1)
#
# This mirrors the standard float32 Mish recipe (PyTorch's nn.Mish forward):
#     softplus(x) = log1p(exp(x))
#     tanh(y)     = 1 - 2 / (exp(2y) + 1)
#     mish        = x * tanh(y)
#
# We avoid tl.expm1 (not available in this triton.language build) by using
# tl.exp directly, which is numerically safe here:
#   - For large negative x, exp(x) underflows to 0 and softplus(x) = log1p(0)
#     = 0 exactly, so mish = x * tanh(0) = 0, matching the reference Mish.
#   - For x <= 0, log1p(exp(x)) is a positive argument, no domain error.
#   - For x > 0, exp(x) grows and log1p(exp(x)) ~= x + log1p(exp(-x)) ~= x.
# The reference's own rounding order is mirrored:  mish -> mish/2 ->
# 0.2*(mish/2) + 0.5 -> clamp.
# ---------------------------------------------------------------------------


@triton.jit
def _mish_hardsigmoid_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # softplus(x) = log1p(exp(x)); exp(x) > 0 always, so log argument > 0.
    sp = tl.log1p(tl.exp(x))

    # tanh(y) = 1 - 2 / (exp(2y) + 1)
    e = tl.exp(2.0 * sp)
    tanh_sp = 1.0 - 2.0 / (e + 1.0)
    mish = x * tanh_sp

    # hardsigmoid(mish / 2) = clamp(0.2 * (mish/2) + 0.5, 0, 1)
    h = 0.2 * (mish * 0.5) + 0.5
    h = tl.minimum(tl.maximum(h, 0.0), 1.0)

    tl.store(OUT + offs, h, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
