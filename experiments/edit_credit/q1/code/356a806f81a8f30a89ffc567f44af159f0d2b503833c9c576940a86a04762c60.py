import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
        acc += tl.abs(x)
    any_val = tl.max(acc) > 0
    b = tl.load(bias_ptr + tl.arange(0, 1))
    v = tl.where(any_val, 1.0, 0.0) + b
    # GELU using Abramowitz-Stegun erf approximation (accurate to ~1.5e-7)
    # erf(x) ~ sign(x) * (1 - (((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t + a0) * exp(-x*x))
    # where t = 1/(1 + p*|x|), p = 0.3275911
    ax = tl.abs(v)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t + 1.0)
    erf_val = tl.where(v >= 0, 1.0, -1.0) * (1.0 - poly * tl.exp(-v * v))
    gelu = v * 0.5 * (1.0 + erf_val)
    tl.store(out_ptr + row * 1 + tl.arange(0, 1), gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (x.shape[0],)
        _any_gelu_kernel[grid](x, self.bias, out, self.in_features, BLOCK=BLOCK)
        return out
