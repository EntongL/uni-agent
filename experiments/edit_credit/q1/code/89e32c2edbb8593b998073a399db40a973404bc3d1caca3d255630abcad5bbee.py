import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, cols)
    # Load full column up to current row (inclusive) and compute cumsum
    # We process rows in order; for each row, sum log(x[0..row, col])
    # Simple approach: load all rows 0..row and sum
    total = tl.zeros((cols,), dtype=tl.float32)
    for r in range(0, row + 1):
        vals = tl.load(x_ptr + r * cols + col)
        total += tl.log(vals)
    tl.store(out_ptr + row * cols + col, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        _log_cumsum_kernel[(rows,)](x, out, rows, cols, BLOCK=cols)
        return out
