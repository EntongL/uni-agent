import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out, in_features: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    x = tl.load(X + row * in_features + offs, mask=mask, other=0.0)
    # any over dim=1: nonzero if any element is nonzero
    any_val = tl.max(tl.abs(x))  # >0 if any nonzero
    any_bool = any_val > 0
    b = tl.load(Bias)
    val = tl.where(any_bool, 1.0, 0.0) + b
    # gelu (tanh approx)
    out = val * tl.sigmoid(1.702 * (val + 0.044715 * tl.pow(val, 3)))
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.bias.shape[0]), device=x.device, dtype=x.dtype)
        _any_gelu_kernel[(x.shape[0],)](x, self.bias, out, self.in_features, BLOCK=1024)
        return out
