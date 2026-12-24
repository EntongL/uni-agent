import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_tanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    z = x * x
    # GELU tanh approximation: z * 0.5 * (1 + tanh(sqrt(2/pi) * (z + 0.044715 z^3)))
    inner = 0.7978845608028654 * (z + 0.044715 * z * z * z)
    out = z * 0.5 * (1.0 + tl.math.tanh(inner))
    tl.store(y_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_tanh_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
