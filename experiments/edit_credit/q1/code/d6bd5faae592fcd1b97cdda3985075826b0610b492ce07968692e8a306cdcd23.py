import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x2 = x * x
    # tanh approximation of GELU (PyTorch nn.GELU default):
    # 0.5 * x2 * (1 + tanh(sqrt(2/pi) * (x2 + 0.044715 * x2^3)))
    sqrt_2pi = tl.sqrt(2.0 / 3.141592653589793)
    inner = sqrt_2pi * (x2 + 0.044715 * x2 * x2 * x2)
    tanh_val = tl.math.tanh(inner)
    result = 0.5 * x2 * (1.0 + tanh_val)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
