import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(
    x_ptr, out_ptr, n_rows, n_cols, diagonal,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_col_blocks = tl.cdiv(n_cols, BLOCK_COLS)
    row_start = (pid // num_col_blocks) * BLOCK_ROWS
    col_start = (pid % num_col_blocks) * BLOCK_COLS

    row = row_start + tl.arange(0, BLOCK_ROWS)
    col = col_start + tl.arange(0, BLOCK_COLS)
    row_mask = row < n_rows
    col_mask = col < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    x = tl.load(x_ptr + row[:, None] * n_cols + col[None, :], mask=mask, other=0)
    result = (x == 0)
    tril_mask = (row[:, None] - col[None, :]) >= -diagonal
    result = tl.where(tril_mask & mask, result, 0)
    tl.store(out_ptr + row[:, None] * n_cols + col[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK_ROWS = 32
        BLOCK_COLS = 32
        grid = (triton.cdiv(n_rows, BLOCK_ROWS) * triton.cdiv(n_cols, BLOCK_COLS),)
        _logical_not_tril_kernel[grid](
            x, out, n_rows, n_cols, self.input_dim,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
