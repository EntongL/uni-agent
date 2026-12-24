import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_rows_kernel(X, Out, scalar, ROWS, COLS, BLOCK: tl.constexpr):
    # Each program handles one row
    row = tl.program_id(0)
    col_idx = tl.arange(0, BLOCK)
    mask = col_idx < COLS
    vals = tl.load(X + row * COLS + col_idx, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Sort this row using selection sort
    result = tl.zeros([BLOCK], dtype=vals.dtype)
    work = vals
    for i in range(COLS):
        cur_min = tl.min(work)
        result = tl.where(col_idx == i, cur_min, result)
        is_min = (work == cur_min)
        min_col = tl.min(tl.where(is_min, col_idx, BLOCK))
        work = tl.where(col_idx == min_col, float('inf'), work)
    tl.store(Out + row * COLS + col_idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty_like(x)
        block = 16
        while block < cols:
            block *= 2
        _add_sort_rows_kernel[(rows,)](x, out, self.scalar, rows, cols, BLOCK=block)
        return out
