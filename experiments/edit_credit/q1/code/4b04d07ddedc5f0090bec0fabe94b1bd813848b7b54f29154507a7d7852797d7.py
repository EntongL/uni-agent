import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Out, NUM_ROWS, NUM_COLS, BLOCK_COLS: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < NUM_COLS
    acc = tl.zeros([BLOCK_COLS], dtype=X.dtype.element_ty)
    for r in range(row_idx + 1):
        vals = tl.load(X + r * NUM_COLS + cols, mask=mask, other=0)
        acc += tl.log(vals)
    tl.store(Out + row_idx * NUM_COLS + cols, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty_like(x)
        grid = (rows,)
        block_cols = 16
        while block_cols < cols:
            block_cols *= 2
        _log_cumsum_kernel[grid](x, out, rows, cols, BLOCK_COLS=block_cols)
        return out
