import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_gelu_kernel(X_PTR, Y_PTR, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)

    # LeakyReLU with default negative_slope = 0.01
    lr = tl.where(x > 0, x, 0.01 * x)

    # GELU exact (approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = tl.sqrt(2.0)
    erf_x = tl.math.erf(lr / sqrt2)
    y = 0.5 * lr * (1.0 + erf_x)

    tl.store(Y_PTR + offsets, y, mask=mask)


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
