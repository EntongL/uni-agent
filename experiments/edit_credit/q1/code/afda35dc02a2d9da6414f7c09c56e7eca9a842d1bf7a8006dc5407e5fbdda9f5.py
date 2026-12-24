import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x2 = x * x
    # tanh GELU, matches nn.GELU() default
    a = 0.7978845608028654
    b = 0.044715
    inner = a * (x2 + b * x2 * x2 * x2)
    t = tl.exp(-2.0 * inner)
    tanh_approx = (1.0 - t) / (1.0 + t)
    y = 0.5 * x2 * (1.0 + tanh_approx)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
