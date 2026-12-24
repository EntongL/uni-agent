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
    # GELU default approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c0 = 0.7978845608028654  # sqrt(2/pi)
    c1 = 0.044715
    x3 = x * x * x
    inner = c0 * (x + c1 * x3)
    e = tl.exp(2.0 * inner)
    tanh_inner = (e - 1.0) / (e + 1.0)
    gelu = 0.5 * x * (1.0 + tanh_inner)
    # LeakyReLU with negative_slope=0.01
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
