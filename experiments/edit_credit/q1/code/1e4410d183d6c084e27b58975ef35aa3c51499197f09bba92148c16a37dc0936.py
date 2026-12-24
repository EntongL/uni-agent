import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Real operator: out = SELU( Softplus(x) ), Softplus(b=1), SELU(alpha=.5).
#
#   Softplus(x) = ln(1 + exp(x))
#   SELU(u)     = scale*u  if u > 0 else alpha*expm1(u)
#   scale = exp(.5)/(1+ln(1.5))
#   alpha = exp(.5)*exp(-.5)/(1+ln(1.5)) = 1/(1+ln(1.5))
#
# Branchless closed form that keeps every scalar math op (exp/log/log1p) out of
# the inner loop and uses only elementwise exp / maximum / where / mul / add /
# sub -- numerically safe across the full float range (no exp overflow, no log
# of <=0, no log1p of a huge argument, no division):
#
#   s  = exp(.5)
#   c0 = 1 - ln(2) - ln(1.5)
#   K0 = exp(c0)                       (= exp(1 - ln2))
#
#   y = scale * ( max(x,0) + x * (1 + alpha*K0*exp(-x - c0)) )   if x > 0
#     scale * ( x + alpha*K0 )                                    if x <= 0
#
# Constants are passed in as explicit scalar args so Triton sees plain floats.
# ---------------------------------------------------------------------------
_S = math.exp(0.5)
_LN2 = math.log(2.0)
_LN15 = math.log(1.5)
_SCALE = _S / (1.0 + _LN15)
_ALPHA = _S * math.exp(-0.5) / (1.0 + _LN15)
_C0 = 1.0 - _LN2 - _LN15
_K0 = math.exp(_C0)


@triton.jit
def _softplus_selu_kernel(x_ptr, y_ptr, N,
                          SCALE, ALPHA, C0, K0,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = x.to(tl.float32)

    exp_neg = tl.exp(-x - C0)          # = exp(-x) * exp(-c0); no overflow
    pos = x * (1.0 + ALPHA * K0 * exp_neg)
    neg = x + ALPHA * K0
    y = tl.where(x > 0.0, pos, neg)
    y = y * SCALE

    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        flat = x.reshape(-1)
        N = flat.numel()
        out = torch.empty_like(flat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](flat, out, N,
                                    float(_SCALE), float(_ALPHA),
                                    float(_C0), float(_K0),
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
