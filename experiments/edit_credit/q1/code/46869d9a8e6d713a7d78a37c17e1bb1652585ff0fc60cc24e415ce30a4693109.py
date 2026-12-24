import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_approx(z):
    # tanh(z) = (1 - e^{-2z}) / (1 + e^{-2z}), computed via exp2
    e = tl.exp2(-2.0 * z * 1.4426950408889634)
    return (1.0 - e) / (1.0 + e)


@triton.jit
def _relu_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.maximum(x, 0.0)
    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654
    k = 0.044715
    inner = c * (x + k * x * x * x)
    y = 0.5 * x * (1.0 + _tanh_approx(inner))
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
