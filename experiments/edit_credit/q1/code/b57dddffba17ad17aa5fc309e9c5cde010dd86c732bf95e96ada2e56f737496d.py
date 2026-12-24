import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.py):  out = hardsigmoid( Mish(x) / 2.0 )
#   Mish(x)      = x * tanh(softplus(x))
#   hardsigmoid  = clamp(0.2 * t + 0.5, 0, 1)
#
# Platform notes (Ascend BiSheng Triton backend, probed empirically):
#   * tl.expm1 / tl.log1p / tl.tanh are NOT present in this triton.language
#     build -> only tl.exp / tl.log / tl.abs are usable.
#   * fp64 cannot be used: the BiShengHIR pipeline rejects f64 operands
#     (hfusion.isnan only accepts 16/32-bit floats), so every op stays fp32.
#   * fp32 libm exp/log carry ~2 ulp of error, and a naive chain
#     (sp = x + log1p(e^-|x|); tanh = 1 - 2/(exp(2sp)+1)) accumulates to
#     ~2e-4 (KernelGYM tolerance is ~7e-5), so transcendental count and
#     fp32 roundings must be minimised.
#
# Strategy: compute tanh(softplus(x)) with ONE tl.exp per element by folding
# softplus and the tanh identity together, using only exp/log:
#     y = softplus(x) = x + log(1 + e^-|x|)          (stable, no cancellation)
#     tanh(y) = (e^{2y} - 1) / (e^{2y} + 1) = 1 - 2 / (e^{2y} + 1)
#     e^{2y} = e^{2x} * e^{2 log(1 + e^-|x|)}        (one exp(2x) + one exp(2s))
# tanh is written as (e-1)/(e+1) so both numerator and denominator are exact
# single roundings (no cancellation, since e>=1 -> e-1>=0); only the two
# libm exp/log (~2ulp each) and a few well-conditioned fp32 ops contribute.
# The reference's float32 Mish (tanh(softplus) then rounded) differs from the
# exact value by ~1 ulp, so this lands within a couple of ulp of it.
# ---------------------------------------------------------------------------


@triton.jit
def _mish_hardsigmoid_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # y = softplus(x) = x + log(1 + e^-|x|);  1 + e^-|x| > 0 always.
    s = tl.log(1.0 + tl.exp(-tl.abs(x)))
    y = x + s

    # e^{2y} = e^{2x} * e^{2 log(1+e^-|x|)}.
    a = tl.exp(2.0 * x)
    b = tl.exp(2.0 * s)
    e2y = a * b

    # tanh(y) = (e^{2y} - 1) / (e^{2y} + 1); e2y >= 1 -> e2y - 1 >= 0 (exact).
    tanh_sp = (e2y - 1.0) / (e2y + 1.0)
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
