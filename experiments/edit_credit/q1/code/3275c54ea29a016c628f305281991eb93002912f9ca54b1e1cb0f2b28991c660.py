import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # Software erf approximation accurate to ~1.5e-7 (Abramowitz & Stegun 26.2.17)
    # For x >= 0: erf(x) = 1 - (((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t * exp(-x^2))
    # t = 1/(1 + p*x), p = 0.3275911
    # For x < 0: erf(x) = -erf(-x)
    abs_x = tl.abs(x)
    sign_x = tl.where(x < 0, -1.0, 1.0)
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496336
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    t = 1.0 / (1.0 + p * abs_x)
    # Polynomial: a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
    # Horner's method: t*(a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))
    poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    err = 1.0 - poly * tl.exp(-abs_x * abs_x)
    return sign_x * err


@triton.jit
def _leaky_relu_gelu_kernel(X, OUT, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # LeakyReLU with negative_slope=0.01
    lr = tl.where(x >= 0, x, 0.01 * x)
    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865476
    erf_val = _erf_approx(lr * inv_sqrt2)
    gelu = 0.5 * lr * (1.0 + erf_val)
    tl.store(OUT + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_gelu_kernel[grid](x_flat, out, n_elements,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
