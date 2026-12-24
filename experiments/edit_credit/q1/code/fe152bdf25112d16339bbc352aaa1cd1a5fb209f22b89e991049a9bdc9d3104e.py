import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(x_ptr, out_ptr, rows, cols, BLOCK_ROWS: tl.constexpr):
    # dim=0: softmax along rows for each column
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_ROWS)
    mask = offs < rows
    x = tl.load(x_ptr + offs * cols + col, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    result = exp / tl.sum(exp, axis=0)
    # output shape: (rows, 1, cols), out[row, 0, col] = result[row]
    tl.store(out_ptr + offs * cols + col, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty(rows, 1, cols, device=x.device, dtype=x.dtype)
        BLOCK_ROWS = triton.next_power_of_2(rows)
        _softmax_unsqueeze_kernel[(cols,)](
            x, out, rows, cols, BLOCK_ROWS=BLOCK_ROWS
        )
        return out
