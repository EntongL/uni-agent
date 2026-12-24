import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _quadruple_square_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    x = tl.square(x)
    x = tl.square(x)
    tl.store(Y + block_index, x, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _quadruple_square_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
