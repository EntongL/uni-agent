import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Real operator for this reference, computed elementwise in fp32:
#
#       out = ReLU( alpha * Softplus(x) ),   alpha = 0.5
#
# Softplus(b=1):  Softplus(x) = ln(1 + exp(x)) = log1p(exp(x)).
# alpha * softplus(x) is a scalar multiple of softplus, so the zero point of
# the downstream ReLU is preserved and the scalar folds into the positive
# branch:
#
#       out = alpha * max(0, softplus(x)) = alpha * max(0, log1p(exp(x)))
#
# This keeps the computation entirely in Triton using only the standard
# elementwise exp / log1p / maximum / mul / add ops (no exp2/log2, no where,
# no division), matching the float32 reference point-for-point.
# ---------------------------------------------------------------------------
_ALPHA = 0.5


@triton.jit
def _relu_half_softplus_kernel(x_ptr, y_ptr, N, ALPHA, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = x.to(tl.float32)

    sp = tl.log1p(tl.exp(x))          # softplus(x)
    y = tl.maximum(sp, 0.0)
    y = y * ALPHA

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
        _relu_half_softplus_kernel[grid](flat, out, N, float(_ALPHA),
                                         BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
