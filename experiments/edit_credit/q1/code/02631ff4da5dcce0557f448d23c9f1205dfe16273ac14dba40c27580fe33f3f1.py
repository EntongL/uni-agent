import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_nr(u):
    # Numerical Recipes / A&H 26.2 erf approx, max |err| ~1.5e-7 (float eval)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    sgn = tl.where(u < 0, -1.0, 1.0)
    ax = tl.abs(u)
    t = 1.0 / (1.0 + p * ax)
    # Horner: (((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t
    h = a5 * t + a4
    h = h * t + a3
    h = h * t + a2
    h = h * t + a1
    h = h * t
    y = 1.0 - h * tl.exp(-(ax * ax))
    return sgn * y


@triton.jit
def _leaky_relu_gelu_kernel(X_PTR, Y_PTR, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    # LeakyReLU with default negative_slope=0.01
    lr = tl.where(x > 0, x, 0.01 * x)
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    ONE_OVER_SQRT2 = 0.7071067811865476
    e = _erf_nr(lr * ONE_OVER_SQRT2)
    gelu = 0.5 * lr * (1.0 + e)
    tl.store(Y_PTR + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
