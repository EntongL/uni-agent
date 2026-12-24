import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_leaky_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    # exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    sqrt2 = tl.sqrt(2.0)
    gelu = x * 0.5 * (1.0 + tl.math.erf(x / sqrt2))
    # leaky_relu with negative_slope=0.01
    y = tl.where(gelu >= 0, gelu, 0.01 * gelu)
    out_ptr = Y + block_offset
    tl.store(out_ptr, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_leaky_relu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
