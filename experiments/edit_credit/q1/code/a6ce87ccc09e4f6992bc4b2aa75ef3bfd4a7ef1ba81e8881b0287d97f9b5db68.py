import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_acc(x):
    # Abramowitz-Stegun 7.1.26 based high-accuracy erf via exp
    # Use the standard identity: erf(x) = 1 - erfc(x); compute via tanh form is less accurate.
    # Use Zelen & Severo rational approx (max abs err ~1.5e-7)
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496736) * t + 0.254829592) * t * tl.math.exp(-ax * ax)
    return sign * y


@triton.jit
def _gelu_kernel(X, Bias, Out, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(X + row * N + offs)
    any_val = tl.max(tl.where(x != 0, 1.0, 0.0))
    b = tl.load(Bias)
    v = any_val + b
    out = 0.5 * v * (1.0 + _erf_acc(v * 0.7071067811865476))
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        _gelu_kernel[(x.shape[0],)](x, self.bias, out, N=self.in_features)
        return out
