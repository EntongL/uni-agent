import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_silu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    xr = tl.maximum(x, 0.0)              # relu
    ysilu = xr * tl.sigmoid(xr)          # silu(relu(x))
    tl.store(Y + block_index, ysilu, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_silu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
