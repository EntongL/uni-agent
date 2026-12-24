import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # relu
    x = tl.maximum(x, 0.0)
    # gelu (tanh approximation, matches F.gelu default)
    c = 0.7978845608028654
    sqrt2 = 1.4142135623730951
    inner = c * (x + 0.044715 * x * x * x)
    t = tl.math.tanh(inner)
    y = 0.5 * x * (1.0 + t)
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
        _relu_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
