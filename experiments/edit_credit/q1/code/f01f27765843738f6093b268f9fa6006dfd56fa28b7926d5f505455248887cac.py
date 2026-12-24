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
    # Exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    gelu = y * 0.5 * (1 + tl.math.erf(y / sqrt2))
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
