import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out, IN_FEATURES, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # reduce over all IN_FEATURES to compute any(x, dim=1)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for start in range(0, IN_FEATURES, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < IN_FEATURES
        x = tl.load(X + row * IN_FEATURES + offs, mask=mask, other=0.0)
        acc += tl.abs(x)
    total = tl.sum(acc, axis=0)
    any_out = tl.where(total != 0, 1.0, 0.0)
    b = tl.load(Bias)
    y = any_out + b
    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654
    inner = c * (y + 0.044715 * y * y * y)
    gelu = 0.5 * y * (1 + tl.math.tanh(inner))
    tl.store(Out + row, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        _any_gelu_kernel[(x.shape[0],)](x, self.bias, out, self.in_features, BLOCK=256)
        return out
