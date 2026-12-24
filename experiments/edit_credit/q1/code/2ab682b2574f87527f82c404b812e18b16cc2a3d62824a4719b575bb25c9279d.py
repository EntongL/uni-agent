import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # High-precision erf via Abramowitz-Stegun / Zelen & Severo style
    # rational approximation accurate to ~1e-7 in float32.
    # Use the standard polynomial fit for erf.
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    # t = 1 / (1 + a*x)
    a = 0.3275911
    t = 1.0 / (1.0 + a * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496736) * t + 0.254829592) * t * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _add_gelu_kernel(x_ptr, bias_ptr, out_ptr, n_elements, input_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    col = offs % input_size
    b = tl.load(bias_ptr + col, mask=mask).to(tl.float32)
    y = x + b
    out = 0.5 * y * (1.0 + _erf_approx(y * 0.70710678118654752440))
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _add_gelu_kernel[grid](
            x, self.bias, out, n_elements, self.input_size, BLOCK=BLOCK,
        )
        return out
