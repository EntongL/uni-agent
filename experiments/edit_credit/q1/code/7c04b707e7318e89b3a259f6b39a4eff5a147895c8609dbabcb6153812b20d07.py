import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(x_ptr, out_ptr, height, width, HW, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    block_start = tl.program_id(1) * BLOCK_SIZE
    pos = block_start + tl.arange(0, BLOCK_SIZE)
    mask = pos < HW
    row = pos // width
    col = pos % width
    x_val = tl.load(x_ptr + b * HW + row * width + col, mask=mask)
    y_val = tl.where(col >= row, x_val, 0)
    tl.store(out_ptr + b * HW + pos, y_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, height, width = x.shape
        HW = height * width
        out = torch.empty((batch_size, HW), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (batch_size, triton.cdiv(HW, BLOCK_SIZE))
        _triu_reshape_kernel[grid](x, out, height, width, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
