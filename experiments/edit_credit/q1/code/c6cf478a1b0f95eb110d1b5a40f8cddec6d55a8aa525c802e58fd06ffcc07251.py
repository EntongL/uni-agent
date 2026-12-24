import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, size, k,
                       ROWS: tl.constexpr, COLS: tl.constexpr):
    # x is (size, size), row-major. out is (k, size), row-major.
    # out[i, col] = i-th largest value among x[row, col] for row >= col.
    col = tl.program_id(0)
    # gather the column values for rows >= col
    rows = col + tl.arange(0, ROWS)
    mask = rows < size
    vals = tl.load(x_ptr + rows * COLS + col, mask=mask, other=float('-inf'))
    # we need the top k values of this column (descending)
    # iterative selection: k times, find max, record, mask it out
    for i in tl.range(0, k):
        m = tl.max(vals)
        tl.store(out_ptr + i * COLS + col, m)
        # mask out the (first) occurrence of the max
        vals = tl.where(vals == m, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        size = x.shape[0]
        out = torch.empty((self.k, size), device=x.device, dtype=x.dtype)
        # pad ROWS to a power of two >= size
        rows_pow2 = 1
        while rows_pow2 < size:
            rows_pow2 *= 2
        _tril_topk_kernel[(size,)](x, out, size, self.k,
                                   ROWS=rows_pow2, COLS=size)
        return out
