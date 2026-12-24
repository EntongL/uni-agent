import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sinc_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    pi_const = 3.141592653589793
    pi_x = pi_const * x
    sin_pi_x = tl.sin(pi_x)
    sinc = tl.where(x == 0, 1.0, sin_pi_x / pi_x)
    y = tl.minimum(x, sinc)
    tl.store(y_ptr + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_sinc_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
