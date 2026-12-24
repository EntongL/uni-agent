import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(
    x_ptr, out_ptr,
    num_rows, num_cols, dim,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if dim == 0:
        # softmax along axis 0: for each column, over rows
        col = tl.program_id(1)
        offs = tl.arange(0, BLOCK)
        mask = offs < num_rows
        vals = tl.load(x_ptr + offs * num_cols + col, mask=mask, other=float('-inf'))
        v = tl.where(mask, vals, float('-inf'))
        m = tl.max(v, axis=0)
        e = tl.exp(v - m)
        s = tl.sum(e, axis=0)
        res = e / s
        # output shape: (num_rows, 1, num_cols)
        # out[row, 0, col]
        tl.store(out_ptr + row * num_cols + col, res)
    else:
        # softmax along axis 1: for each row, over cols
        offs = tl.arange(0, BLOCK)
        mask = offs < num_cols
        vals = tl.load(x_ptr + row * num_cols + offs, mask=mask, other=float('-inf'))
        v = tl.where(mask, vals, float('-inf'))
        m = tl.max(v, axis=0)
        e = tl.exp(v - m)
        s = tl.sum(e, axis=0)
        res = e / s
        # output shape: (num_rows, 1, num_cols)
        tl.store(out_ptr + row * num_cols + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        num_rows = shape[0]
        num_cols = shape[1]
        out = torch.empty((num_rows, 1, num_cols), dtype=x.dtype, device=x.device)
        BLOCK = 128
        if self.dim == 0:
            grid = (num_rows, num_cols)
        else:
            grid = (num_rows,)
        _softmax_unsqueeze_kernel[grid](
            x, out, num_rows, num_cols, self.dim,
            BLOCK=BLOCK,
        )
        return out
