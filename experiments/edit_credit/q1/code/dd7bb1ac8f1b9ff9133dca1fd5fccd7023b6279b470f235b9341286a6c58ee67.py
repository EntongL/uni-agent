import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Out, NUM_ROWS, COLS, BLOCK_ROWS: tl.constexpr):
    cols = tl.arange(0, COLS)
    running = tl.zeros([COLS], dtype=X.dtype.element_ty)
    for r in range(0, NUM_ROWS):
        row = tl.load(X + r * COLS + cols)
        logv = tl.log(row)
        running += logv
        tl.store(Out + r * COLS + cols, running)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        num_rows = x.shape[0]
        cols = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_ROWS = triton.next_power_of_2(num_rows)
        _log_cumsum_kernel[(1,)](x, out, num_rows, cols, BLOCK_ROWS=BLOCK_ROWS)
        return out
