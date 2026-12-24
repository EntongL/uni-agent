import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x):
    # tanh(x) = (e^x - e^-x) / (e^x + e^-x)
    e2x = tl.exp(2.0 * x)
    return (e2x - 1.0) / (e2x + 1.0)


@triton.jit
def _pow_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x2 = x * x
    # tanh-approx GELU on x2 (matches nn.GELU() / torch.nn.GELU default)
    sqrt2_over_pi = 0.79788456080286535588
    c = 0.044715
    inner = x2 * (sqrt2_over_pi * (1.0 + c * x2 * x2))
    y = 0.5 * x2 * (1.0 + _tanh_kernel(inner))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
