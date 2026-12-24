import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(
    x_ptr, out_ptr,
    rows, cols, dim,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    # Input shape: [rows, cols]
    # dim=0: softmax along axis 0 (rows), output shape [rows, 1, cols]
    # dim=1: softmax along axis 1 (cols), output shape [rows, cols, 1]
    if dim == 1:
        # softmax along cols, each row is independent
        row = pid
        if row >= rows:
            return
        offs = tl.arange(0, BLOCK_COLS)
        mask = offs < cols
        x = tl.load(x_ptr + row * cols + offs, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp_x = tl.exp(x - x_max)
        out = exp_x / tl.sum(exp_x, axis=0)
        # output shape [rows, cols, 1]: out[row, col, 0]
        tl.store(out_ptr + (row * cols + offs), out, mask=mask)
    else:
        # dim=0: softmax along rows, each column is independent
        # output shape [rows, 1, cols]: out[row, 0, col] = out[row * cols + col]
        col = pid
        if col >= cols:
            return
        offs = tl.arange(0, BLOCK_ROWS)
        mask = offs < rows
        x = tl.load(x_ptr + offs * cols + col, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp_x = tl.exp(x - x_max)
        out = exp_x / tl.sum(exp_x, axis=0)
        tl.store(out_ptr + offs * cols + col, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty((rows, 1, cols) if self.dim == 0 else (rows, cols, 1),
                          device=x.device, dtype=x.dtype)
        if self.dim == 1:
            grid = (rows,)
            BLOCK_ROWS = 1
            BLOCK_COLS = triton.next_power_of_2(cols)
        else:
            grid = (cols,)
            BLOCK_ROWS = triton.next_power_of_2(rows)
            BLOCK_COLS = 1
        _softmax_unsqueeze_kernel[grid](
            x, out, rows, cols, self.dim,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
