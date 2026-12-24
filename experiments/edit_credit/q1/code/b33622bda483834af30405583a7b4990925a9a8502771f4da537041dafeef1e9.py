import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_sqrt_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    x = tl.floor(x)
    x = tl.sqrt(x)
    tl.store(Y + block_off, x, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_sqrt_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
