import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(
    x_ptr, out_ptr, n_rows, n_cols, diagonal,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    row = tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_COLS)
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
        grid = (1,)
        _logical_not_tril_kernel[grid](
            x, out, n_rows, n_cols, self.input_dim,
            BLOCK_ROWS=triton.next_power_of_2(n_rows),
            BLOCK_COLS=triton.next_power_of_2(n_cols),
        )
        return out
