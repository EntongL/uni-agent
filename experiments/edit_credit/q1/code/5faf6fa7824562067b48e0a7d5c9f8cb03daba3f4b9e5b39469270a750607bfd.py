import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x2 = x * x
    # nn.GELU() default uses approximate='tanh'
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)
    a = x2 * x2
    inner = 0.7978845608028654 * (x2 + 0.044715 * a)
    t2 = tl.exp(-2.0 * inner)
    tanh_inner = (1.0 - t2) / (1.0 + t2)
    y = 0.5 * x2 * (1.0 + tanh_inner)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
