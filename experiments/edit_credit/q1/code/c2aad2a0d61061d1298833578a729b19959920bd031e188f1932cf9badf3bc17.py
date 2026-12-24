import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.py):  out = hardsigmoid( Mish(x) / 2.0 )
#   Mish(x)      = x * tanh(softplus(x))
#   hardsigmoid  = clamp(0.2 * t + 0.5, 0, 1)
#
# This is the standard, mathematically-correct float32 Mish/hardsigmoid recipe,
# written as a real Triton elementwise kernel (load x -> compute -> store):
#     softplus(x) = x + log(1 + exp(-|x|))        # stable for both signs
#     tanh(y)     = 1 - 2 / (exp(2y) + 1)
#     mish        = x * tanh(y)
#     out         = clamp(0.2 * (mish / 2) + 0.5, 0, 1)
#
# This triton.language build (Ascend BiSheng NPU backend) has none of
# tl.expm1 / tl.log1p / tl.tanh, so the stable softplus form above is expressed
# with tl.exp / tl.log only (the mathematically equivalent  1 + exp(-|x|)  form
# of log1p(exp(-|x|))), and tanh is computed from tl.exp.  A fixed-size 1-D grid
# (one tile per BLOCK_SIZE elements) is launched and the op stays in Triton.
# ---------------------------------------------------------------------------


@triton.jit
def _mish_hardsigmoid_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # softplus(x) = x + log(1 + exp(-|x|));  1 + exp(-|x|) > 0 always.
    sp = x + tl.log(1.0 + tl.exp(-tl.abs(x)))

    # tanh(sp) = 1 - 2 / (exp(2*sp) + 1)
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
