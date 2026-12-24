import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(
    x_ptr, out_ptr, n_rows, n_cols, input_dim,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_block = tl.cdiv(n_rows, BLOCK_ROWS)
    row_start = pid * BLOCK_ROWS
    row_off = row_start + tl.arange(0, BLOCK_ROWS)
    col_off = tl.arange(0, BLOCK_COLS)
    row_mask = row_off < n_rows
    col_mask = col_off < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    vals = tl.load(x_ptr + row_off[:, None] * n_cols + col_off[None, :], mask=mask, other=0)
    not_vals = ~vals.to(tl.int1)
    # keep only elements where row >= col - input_dim  (tril with diagonal=input_dim)
    tril_mask = (row_off[:, None] >= col_off[None, :] - input_dim)
    result = tl.where(tril_mask, not_vals, 0)
    tl.store(out_ptr + row_off[:, None] * n_cols + col_off[None, :], result.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK_ROWS = 128
        BLOCK_COLS = 128
        grid = (triton.cdiv(n_rows, BLOCK_ROWS),)
        _logical_not_tril_kernel[grid](x, out, n_rows, n_cols, self.input_dim,
                                       BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
        return out
