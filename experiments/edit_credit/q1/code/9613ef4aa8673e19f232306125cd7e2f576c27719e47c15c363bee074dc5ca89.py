import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_gelu_kernel(X_ptr, OUT_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    # LeakyReLU with negative_slope=0.01
    lr = tl.where(x > 0, x, 0.01 * x)
    # GELU exact: 0.5 * lr * (1 + erf(lr * inv_sqrt2))
    # Use high-precision erf via Zelen & Severo (A&S 7.1.26) polynomial
    # to avoid NPU hardware erf instruction precision differences.
    _inv_sqrt2 = 0.7071067811865476
    z = lr * _inv_sqrt2
    # erf(z) for all real z using sign symmetry
    az = tl.abs(z)
    # A&S 7.1.26: erf(x) ~= 1 - (a1*t + a2*t^2 + ... + a5*t^5) * exp(-x*x)
    # t = 1/(1 + p*x), p=0.3275911
    _p = 0.3275911
    t = 1.0 / (1.0 + _p * az)
    # Horner form for polynomial in t: a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
    # = t * (a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))
    _a1 = 0.254829592
    _a2 = -0.284496336
    _a3 = 1.421413741
    _a4 = -1.453152027
    _a5 = 1.061405429
    poly = t * (_a1 + t * (_a2 + t * (_a3 + t * (_a4 + t * _a5))))
    erf_pos = 1.0 - poly * tl.exp(-az * az)
    erf_z = tl.where(z >= 0, erf_pos, -erf_pos)
    gelu = 0.5 * lr * (1.0 + erf_z)
    tl.store(OUT_ptr + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
