import torch
import triton
import triton.language as tl


@triton.jit
def _cummin_dim0_kernel(X, OUT,
                        ROWS, COLS,
                        BLOCK_COLS: tl.constexpr):
    # Each program handles a block of columns [pid0*BLOCK_COLS, (pid0+1)*BLOCK_COLS)
    # and computes cumulative min along dim 0 (ROWS axis) for those columns.
    pid0 = tl.program_id(0)
    col_start = pid0 * BLOCK_COLS
    col_offs = col_start + tl.arange(0, BLOCK_COLS)
    col_mask = col_offs < COLS

    # running min over columns, initialized to +inf
    rmin = tl.full((BLOCK_COLS,), float("+inf"), dtype=X.dtype.element_ty)

    for i in range(ROWS):
        row_ptr = X + i * COLS + col_offs
        x_row = tl.load(row_ptr, mask=col_mask, other=float("+inf"))
        rmin = tl.minimum(rmin, x_row)
        out_ptr = OUT + i * COLS + col_offs
        tl.store(out_ptr, rmin, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        ROWS, COLS = x.shape
        OUT = torch.empty_like(x)
        np2 = triton.next_power_of_2(COLS)
        BLOCK_COLS = np2 if np2 <= 256 else 256
        num_col_blocks = triton.cdiv(COLS, BLOCK_COLS)
        _cummin_dim0_kernel[(num_col_blocks,)](x, OUT, ROWS, COLS, BLOCK_COLS=BLOCK_COLS)
        return OUT
