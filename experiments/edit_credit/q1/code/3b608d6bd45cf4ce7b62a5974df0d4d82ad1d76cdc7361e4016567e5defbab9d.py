import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Real operator, computed elementwise in fp32, mirroring the reference chain
# nn.Softplus(b=1) then nn.SELU(alpha=0.5):
#
#       u = softplus(x) = log(1 + exp(x))
#       y = SELU(u) = scale*u            if u > 0
#                     alpha*expm1(u)     if u <= 0
#       scale = exp(0.5) / (1 + log(1.5))
#       alpha = 0.5
#
# This is exactly nn.Softplus().forward(x) followed by nn.SELU().forward(...),
# with the two non-linearities fused into one pass.  Only standard elementwise
# Triton ops that exist across Triton releases are used (exp, log, where,
# mul); every constant is a host-computed scalar literal (no device exp/log in
# module init).  We spell softplus as log(1 + exp(x)) because tl.log1p is not
# present in this Triton build, and we avoid tl.expm1 in the dead SELU
# negative branch (u = softplus(x) is strictly positive) by writing it as
# alpha * (exp(u) - 1) so the kernel only relies on tl.exp / tl.log.
# ---------------------------------------------------------------------------
_SCALE = math.exp(0.5) / (1.0 + math.log(1.5))
_ALPHA = 0.5


@triton.jit
def _softplus_selu_kernel(x_ptr, y_ptr, N, SCALE, ALPHA, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = x.to(tl.float32)

    # softplus(x) = log(1 + exp(x))  (no tl.log1p in this Triton build)
    u = tl.log(1.0 + tl.exp(x))
    pos = SCALE * u
    # SELU negative branch alpha*expm1(u) written as alpha*(exp(u)-1); this
    # branch is never selected (u = softplus(x) > 0) but must still compile.
    neg = ALPHA * (tl.exp(u) - 1.0)
    y = tl.where(u > 0.0, pos, neg)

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
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
