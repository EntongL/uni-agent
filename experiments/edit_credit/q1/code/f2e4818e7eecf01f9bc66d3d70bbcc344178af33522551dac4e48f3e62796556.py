import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (match torch.nn.SELU defaults)
ALPHA: tl.constexpr = 1.0507009873554804934193349852946
SCALE: tl.constexpr = 1.0507009873554804934193349852946


@triton.jit
def _softplus_selu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # Softplus (beta=1, threshold=20): log(1+exp(x)), x if x>20
    s = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    # SELU: scale*max(0,s) if s>=0 else scale*alpha*expm1(s/scale)
    # expm1(z) = exp(z) - 1
    z = s / SCALE
    selu_neg = SCALE * ALPHA * (tl.exp(z) - 1.0)
    selu_pos = SCALE * s
    y = tl.where(s >= 0.0, selu_pos, selu_neg)

    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        out = torch.empty_like(x)
        xflat = x.contiguous().view(-1)
        oflat = out.view(-1)
        n_elements = xflat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](xflat, oflat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
