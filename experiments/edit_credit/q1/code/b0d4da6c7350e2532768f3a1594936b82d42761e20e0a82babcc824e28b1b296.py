import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(X, Y, Out, n_rows, n_cols, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    # Sum along dim 0 (rows). x, y are [n_rows, n_cols].
    # Each program handles a block of columns; accumulates over all rows.
    col_block = tl.program_id(0)
    col_off = col_block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    col_mask = col_off < n_cols
    acc = tl.zeros([BLOCK_COLS], dtype=tl.float32)
    for r in range(0, n_rows, BLOCK_ROWS):
        row_off = r + tl.arange(0, BLOCK_ROWS)
        row_mask = row_off < n_rows
        mask = row_mask[:, None] & col_mask[None, :]
        xv = tl.load(X + row_off[:, None] * n_cols + col_off[None, :], mask=mask, other=0.0)
        yv = tl.load(Y + row_off[:, None] * n_cols + col_off[None, :], mask=mask, other=0.0)
        eq = (xv == yv).to(tl.float32)
        acc += tl.sum(eq, axis=0)
    tl.store(Out + col_off, acc, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[1], device=x.device, dtype=torch.float32)
        n_rows, n_cols = x.shape
        BLOCK_COLS = 128
        BLOCK_ROWS = 32
        grid = (triton.cdiv(n_cols, BLOCK_COLS),)
        _eq_sum_kernel[grid](x, y, out, n_rows, n_cols,
                             BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
        return out
