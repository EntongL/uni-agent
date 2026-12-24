import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * in_features + tl.arange(0, BLOCK))
    any_val = tl.max(tl.abs(x))
    any_bool = (any_val != 0).to(x.dtype)
    b = tl.load(Bias + tl.arange(0, 1))
    y = any_bool + b
    # GELU (erf form)
    gelu = 0.5 * y * (1.0 + tl.math.erf(y * 0.7071067811865476))
    tl.store(Out + row, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.bias.shape[0]), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(self.in_features)
        _any_gelu_kernel[(x.shape[0],)](x, self.bias, out, self.in_features, BLOCK=BLOCK)
        return out
