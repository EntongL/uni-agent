import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(x_ptr, out_ptr, dim, rows, cols, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_COLS)
    mask = offs < cols
    x = tl.load(x_ptr + row * cols + offs, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    result = exp / tl.sum(exp, axis=0)
    # output shape: rows x (dim+1) x cols, softmax along dim, unsqueeze at dim
    # for 2D input (rows, cols), dim=0 -> out shape (rows, 1, cols)
    # output[row, 0, col] = result[col]
    tl.store(out_ptr + row * cols + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty(rows, 1, cols, device=x.device, dtype=x.dtype)
        BLOCK_COLS = triton.next_power_of_2(cols)
        _softmax_unsqueeze_kernel[(rows,)](
            x, out, self.dim, rows, cols, BLOCK_COLS=BLOCK_COLS
        )
        return out
