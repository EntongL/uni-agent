import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # High-precision erf using A&S 7.1.26 rational approximation
    # Max error ~1.5e-7, valid for all real x
    # erf(x) = sign(x) * (1 - ((a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x)))
    # t = 1 / (1 + p*|x|), p = 0.3275911
    abs_x = tl.abs(x)
    sign_x = tl.where(x < 0, -1.0, 1.0)
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496336
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    t = 1.0 / (1.0 + p * abs_x)
    # polynomial: a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t3 * t2
    poly = a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5
    erf_val = sign_x * (1.0 - poly * tl.exp(-abs_x * abs_x))
    return erf_val


@triton.jit
def _leaky_relu_gelu_kernel(X_ptr, OUT_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    # LeakyReLU with default negative_slope=0.01
    lr = tl.where(x > 0, x, 0.01 * x)
    # exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    INV_SQRT2 = 0.70710678118654752440
    erf_arg = lr * INV_SQRT2
    erf_val = _erf_approx(erf_arg)
    gelu = lr * 0.5 * (1.0 + erf_val)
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
