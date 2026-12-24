import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_leaky_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # GELU (tanh approximation, matches torch.nn.functional.gelu default)
    sqrt2_over_sqrt_pi = 0.7978845608028654
    c = 0.044715
    inner = sqrt2_over_sqrt_pi * (x + c * x * x * x)
    tanh_inner = tl.math.tanh(inner)
    gelu = 0.5 * x * (1.0 + tanh_inner)
    # LeakyReLU with default negative_slope = 0.01
    y = tl.where(gelu > 0, gelu, 0.01 * gelu)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_leaky_relu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
