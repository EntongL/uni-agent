import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_ge_kernel(x, y, out,
                        n_x, n_y,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_val = tl.load(x + row)
    start_col = tl.program_id(1) * BLOCK_SIZE
    col_offsets = start_col + tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_y
    y_val = tl.load(y + col_offsets, mask=mask)
    result = x_val >= y_val
    tl.store(out + row * n_y + col_offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n_x = x.shape[0]
        n_y = y.shape[0]
        out = torch.empty((n_x, n_y), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 16
        grid = (n_x, triton.cdiv(n_y, BLOCK_SIZE))
        _meshgrid_ge_kernel[grid](x, y, out, n_x, n_y, BLOCK_SIZE=BLOCK_SIZE)
        return out
