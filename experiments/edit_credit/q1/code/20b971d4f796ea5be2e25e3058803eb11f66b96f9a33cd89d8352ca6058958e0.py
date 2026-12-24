import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (match torch.nn.SELU defaults)
ALPHA = 1.0507009873554804934193349852946
SCALE = 1.0507009873554804934193349852946
LOG2E = 1.442695040888963407359924681001892137426645954152984


@triton.jit
def _softplus_selu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # Softplus (beta=1, threshold=20): log(1+exp(x)), x if x>20
    s = tl.where(x > 20.0, x, tl.math.log1p(tl.exp(x)))

    # SELU: scale*max(0,s) if s>=0 else scale*alpha*expm1(s/scale)
    y = tl.where(s >= 0.0, SCALE * s, SCALE * ALPHA * tl.math.expm1(s / SCALE))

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
