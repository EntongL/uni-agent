import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, size, k,
                       ROWS: tl.constexpr, COLS: tl.constexpr):
    # x is (size, size), row-major. out is (k, size), row-major.
    # out[i, col] = i-th largest value among x[row, col] for row >= col,
    # matching torch.topk: descending value, ties -> smallest row index.
    col = tl.program_id(0)
    rows = col + tl.arange(0, ROWS)
    mask = rows < size
    vals = tl.load(x_ptr + rows * COLS + col, mask=mask, other=float('-inf'))
    # track which entries are still alive
    alive = mask
    for i in tl.range(0, k):
        # candidate value: -inf where not alive
        cand = tl.where(alive, vals, float('-inf'))
        # winner = max value; on tie, smallest row index.
        # Compute best value
        best = tl.max(cand, axis=0)
        # among entries equal to best, pick smallest row index
        # is_best: entry equals best and alive
        is_best = (cand == best) & alive
        # smallest row index among is_best: use argmin of (row where is_best else big)
        row_idx = tl.where(is_best, rows, 2147483647)
        win_row = tl.min(row_idx, axis=0)
        tl.store(out_ptr + i * COLS + col, best)
        # kill the winner entry
        alive = alive & (rows != win_row)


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
