import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_ge_kernel(x_ptr, y_ptr, out_ptr,
                        n_x, n_y,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # index into y
    col_start = tl.program_id(1) * BLOCK_SIZE

    y_val = tl.load(y_ptr + row)
    cols = col_start + tl.arange(0, BLOCK_SIZE)
    mask = cols < n_x
    x_vals = tl.load(x_ptr + cols, mask=mask)
    result = x_vals >= y_val
    tl.store(out_ptr + row * n_x + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n_x = x.numel()
        n_y = y.numel()
        out = torch.empty((n_y, n_x), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 16
        grid = (n_y, triton.cdiv(n_x, BLOCK_SIZE))
        _meshgrid_ge_kernel[grid](x, y, out, n_x, n_y, BLOCK_SIZE=BLOCK_SIZE)
        return out
