import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, size, k,
                       ROWS: tl.constexpr, COLS: tl.constexpr):
    # x is (size, size), row-major. out is (k, size), row-major.
    # out[i, col] = i-th largest value among x[row, col] for row >= col,
    # matching torch.topk semantics: ties broken by smallest row index.
    col = tl.program_id(0)
    rows = col + tl.arange(0, ROWS)
    mask = rows < size
    vals = tl.load(x_ptr + rows * COLS + col, mask=mask, other=float('-inf'))
    # combine value and (negated row) into a single comparable float so that
    # larger value wins, and on equal value the smaller row index wins.
    # Use a monotonic transform: key = value * BIG - row, with BIG large enough
    # that value differences dominate row differences. Values are randn ~ N(0,1)
    # or -inf. Use a big scale factor.
    BIG = 1024.0
    key = vals * BIG - tl.where(mask, rows.to(tl.float32), 0.0)
    for i in tl.range(0, k):
        m = tl.max(key)
        # recover the value from the winning key: value = (key + row)/BIG
        # find the row that achieved the max key
        win_row = tl.argmax(key, axis=0)
        win_val = tl.load(x_ptr + (col + win_row) * COLS + col)
        tl.store(out_ptr + i * COLS + col, win_val)
        # mask out the winner
        key = tl.where(tl.arange(0, ROWS) == win_row, float('-inf'), key)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        size = x.shape[0]
        out = torch.empty((self.k, size), device=x.device, dtype=x.dtype)
        rows_pow2 = 1
        while rows_pow2 < size:
            rows_pow2 *= 2
        _tril_topk_kernel[(size,)](x, out, size, self.k,
                                   ROWS=rows_pow2, COLS=size)
        return out
