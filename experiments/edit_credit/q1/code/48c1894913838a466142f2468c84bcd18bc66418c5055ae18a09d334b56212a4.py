import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, Out, ROWS, COLS, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    rows_per_block = tl.num_programs(0) // 1
    # Each program handles BLOCK_ROWS rows starting at pid * BLOCK_ROWS
    row_start = pid * BLOCK_ROWS
    row_offs = row_start + tl.arange(0, BLOCK_ROWS)
    row_mask = row_offs < ROWS
    col_offs = tl.arange(0, BLOCK_COLS)
    ptrs = X + row_offs[:, None] * COLS + col_offs[None, :]
    vals = tl.load(ptrs, mask=row_mask[:, None], other=0.0)
    # compute isnan: a value is NaN if it's not equal to itself
    is_nan = (vals != vals).to(X.dtype.element_ty)
    # softmax along columns (dim=1)
    row_max = tl.max(is_nan, axis=1)
    exp_vals = tl.exp(is_nan - row_max[:, None])
    row_sum = tl.sum(exp_vals, axis=1)
    result = exp_vals / row_sum[:, None]
    out_ptrs = Out + row_offs[:, None] * COLS + col_offs[None, :]
    tl.store(out_ptrs, result, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_ROWS = 128
        BLOCK_COLS = 64
        grid = (rows // BLOCK_ROWS,)
        _isnan_softmax_kernel[grid](x, out, rows, cols, BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
        return out
