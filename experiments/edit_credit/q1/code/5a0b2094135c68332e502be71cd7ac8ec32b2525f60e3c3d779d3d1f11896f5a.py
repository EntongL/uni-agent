import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_poly(x):
    # Even polynomial: cos(x) = sum_{k=0}^{7} c_k * x^(2k)
    # Horner in t = x^2
    t = x * x
    p = -0.00000000275573192240
    p = p * t + 0.00000008333333333333
    p = p * t - 0.00000138888888888889
    p = p * t + 0.00004166666666666667
    p = p * t - 0.00083333333333333333
    p = p * t + 0.01666666666666666667
    p = p * t - 0.5
    p = p * t + 1.0
    return p


@triton.jit
def _sin_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = _cos_poly(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sin_cos_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
