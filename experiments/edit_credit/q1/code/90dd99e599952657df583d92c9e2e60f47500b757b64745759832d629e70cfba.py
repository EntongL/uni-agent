import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Elementwise operator: Y = gelu(x^2), tanh-approx GELU (matches nn.GELU()).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x2 = x * x
    # tanh-approx GELU: 0.5*x*(1+tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
    c0 = 0.79788456080286535590  # sqrt(2/pi)
    c1 = 0.044715
    inner = c0 * (x2 + c1 * x2 * x2)
    # tanh(z) = 1 - 2/(exp(2z)+1)
    e = tl.exp(2.0 * inner)
    tanh_val = 1.0 - 2.0 / (e + 1.0)
    y = 0.5 * x2 * (1.0 + tanh_val)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
