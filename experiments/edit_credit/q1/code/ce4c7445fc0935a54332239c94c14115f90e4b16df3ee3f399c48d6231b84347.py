import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(x_ptr, out_ptr, rows, cols, clamp_val, ROWS_PER_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK
    row_idx = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = row_idx < rows
    col_idx = tl.arange(0, cols)
    # load tile [ROWS_PER_BLOCK, cols]
    ptrs = x_ptr + row_idx[:, None] * cols + col_idx[None, :]
    mask = row_mask[:, None]
    x = tl.load(ptrs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    x_max = tl.max(x, axis=1)
    exp = tl.exp(x - x_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]
    out_ptrs = out_ptr + row_idx[:, None] * cols + col_idx[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        ROWS_PER_BLOCK = 16
        grid = (triton.cdiv(rows, ROWS_PER_BLOCK),)
        _clamp_softmax_kernel[grid](x, out, rows, cols, self.clamp_val, ROWS_PER_BLOCK)
        return out
