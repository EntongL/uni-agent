import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (must match nn.SELU defaults); annotated constexpr for @jit access
SELU_SCALE: tl.constexpr = 1.0507009873554805
SELU_ALPHA: tl.constexpr = 1.0507009873554804934
SOFTPLUS_THRESHOLD: tl.constexpr = 20.0


@triton.jit
def _softplus_selu_kernel(X, Y, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + offs, mask=mask)

    # Softplus (beta=1, threshold=20): where(x > 20, x, log1p(exp(x)))
    xp = tl.where(x > SOFTPLUS_THRESHOLD, x, tl.log(1.0 + tl.exp(x)))

    # SELU: scale*max(xp,0) + scale*alpha*expm1(min(xp,0))
    # expm1(x) == exp(x) - 1 exactly (float64) when x <= 0
    xp_neg = tl.minimum(xp, 0.0)
    expm1_neg = tl.exp(xp_neg) - 1.0
    out = SELU_SCALE * tl.maximum(xp, 0.0) + SELU_SCALE * SELU_ALPHA * expm1_neg

    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        xf = x.view(-1, self.input_features)
        batch, feats = xf.shape
        M = batch * feats
        xflat = xf.contiguous().view(-1)
        out = torch.empty_like(xflat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](xflat, out, M, BLOCK_SIZE=BLOCK_SIZE)
        out = out.view(batch, feats)
        return out
