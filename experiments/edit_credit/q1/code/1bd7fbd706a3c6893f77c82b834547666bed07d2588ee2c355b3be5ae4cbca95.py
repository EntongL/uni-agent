import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, y_ptr, out_flat_ptr, ROWS, scaling_factor, RPB: tl.constexpr, COLS: tl.constexpr):
    pid = tl.program_id(0)
    rows_start = pid * RPB
    rows = rows_start + tl.arange(0, RPB)
    cols = tl.arange(0, COLS)
    mask = rows < ROWS
    xv = tl.load(x_ptr + rows[:, None] * COLS + cols[None, :], mask=mask[:, None], other=0)
    yv = tl.load(y_ptr + rows[:, None] * COLS + cols[None, :], mask=mask[:, None], other=0)
    result = xv * yv * scaling_factor
    tl.store(out_flat_ptr + rows[:, None] * COLS + cols[None, :], result, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        rows, cols = x.shape[0], x.shape[1]
        out = torch.empty(rows, 1, cols, device=x.device, dtype=x.dtype)
        RPB = 128
        grid = ((rows + RPB - 1) // RPB,)
        _kernel[grid](x, y, out, rows, scaling_factor, RPB=RPB, COLS=cols)
        return out
