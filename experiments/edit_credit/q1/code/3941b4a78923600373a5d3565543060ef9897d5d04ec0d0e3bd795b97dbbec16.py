import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    # High-accuracy erf approximation (Wichura / A&S style) in fp32.
    # Uses the rational approximation from Numerical Recipes (max err ~1.2e-7).
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496736) * t + 0.254829592) * t * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    vals = tl.load(x_ptr + row * in_features + offs, mask=mask, other=0.0)
    any_val = tl.max(tl.abs(vals)) > 0
    result = tl.where(any_val, 1.0, 0.0)
    b = tl.load(bias_ptr)
    y = result + b
    # GELU exact (erf form)
    out = 0.5 * y * (1.0 + _erf(y * 0.7071067811865476))
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(self.in_features)
        _any_gelu_kernel[(x.shape[0],)](
            x, self.bias, out, self.in_features, BLOCK=BLOCK
        )
        return out
