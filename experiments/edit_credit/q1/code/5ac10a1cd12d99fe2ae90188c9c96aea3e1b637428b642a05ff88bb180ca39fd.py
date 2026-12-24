import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # High-precision erf using rational approximation (Numerical Recipes)
    # Accurate to ~1.5e-7
    abs_x = tl.abs(x)
    sign_x = tl.where(x >= 0, 1.0, -1.0)
    t = 1.0 / (1.0 + 0.3275911 * abs_x)
    # Polynomial: 1 - t*(0.254829592 + t*(-1.421413741 + t*(1.453152027 + t*(-1.061405429 + t*0.254829592))))
    # Actually the standard form:
    # p = 1 - (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t
    p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
         - 0.284496736) * t + 0.254829592) * t
    result = sign_x * (1.0 - p * tl.exp(-abs_x * abs_x))
    return result


@triton.jit
def _gelu_fmod_kernel(x_ptr, out_ptr, n_elements, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU (exact erf form) using high-precision erf
    c = 0.7071067811865476  # 1/sqrt(2)
    y = 0.5 * x * (1.0 + _erf_approx(x * c))
    # IEEE fmod: y - mod * trunc(y / mod)
    q_pos = tl.math.floor(y / mod)
    q_neg = -tl.math.floor(-y / mod)
    q = tl.where(y >= 0, q_pos, q_neg)
    result = y - mod * q
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_fmod_kernel[grid](x, out, n_elements, self.mod, BLOCK=BLOCK)
        return out
