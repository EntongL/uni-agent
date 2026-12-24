import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_leaky_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # GELU (tanh approximation)
    x = x.to(tl.float32)
    c = 0.7978845608028654
    sqrt2_over_sqrt_pi = 0.7978845608028654
    inner = c * (x + 0.044715 * x * x * x)
    tanh_val = tl.math.tanh(inner)
    gelu = 0.5 * x * (1.0 + tanh_val)
    # Leaky ReLU (default negative_slope=0.01)
    y = tl.where(gelu > 0, gelu, 0.01 * gelu)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_leaky_relu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
