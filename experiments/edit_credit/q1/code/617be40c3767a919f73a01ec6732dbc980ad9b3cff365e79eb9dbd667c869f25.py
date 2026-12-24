import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # High-accuracy erf approximation (Zelen & Severo), max abs err ~1.5e-7
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _sub_gelu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    diff = x - y
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    result = 0.5 * diff * (1.0 + _erf_approx(diff * 0.7071067811865476))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sub_gelu_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
