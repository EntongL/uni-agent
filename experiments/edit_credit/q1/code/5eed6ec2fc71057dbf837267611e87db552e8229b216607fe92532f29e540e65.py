import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(x_ptr, out_ptr, n_cols, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    if dim == 0:
        # input shape (n_cols, n_rows); softmax along dim 0
        x = tl.load(x_ptr + cols * n_cols + row, mask=mask, other=float('-inf'))
        x_max = tl.max(x)
        e = tl.exp(x - x_max)
        out = e / tl.sum(e)
        # output shape (n_cols, 1, n_rows); out[row, 0, col] = out[row, col]
        tl.store(out_ptr + cols * n_rows + row, out, mask=mask)
    else:
        # input shape (n_rows, n_cols); softmax along dim 1
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
        x_max = tl.max(x)
        e = tl.exp(x - x_max)
        out = e / tl.sum(e)
        # output shape (n_rows, 1, n_cols); out[row, 0, col] = out[row, col]
        tl.store(out_ptr + row * n_cols + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if self.dim == 0:
            n_cols, n_rows = shape[0], shape[1]
            out_shape = (n_cols, 1, n_rows)
            grid = (n_cols,)
        else:
            n_rows, n_cols = shape[0], shape[1]
            out_shape = (n_rows, 1, n_cols)
            grid = (n_rows,)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n_cols))
        _softmax_unsqueeze_kernel[grid](
            x, out, n_cols, self.dim,
            n_rows=n_rows, BLOCK=BLOCK,
        )
        return out
