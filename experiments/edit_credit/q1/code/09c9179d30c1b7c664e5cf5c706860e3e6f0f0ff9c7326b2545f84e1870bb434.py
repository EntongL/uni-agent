import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, size, k,
                       ROWS: tl.constexpr, COLS: tl.constexpr):
    # x is (size, size), row-major. out is (k, size), row-major.
    # torch.tril(x, 0) zeros the strict upper triangle (rows < col -> 0).
    # out[i, col] = i-th largest of the full column of tril(x), descending,
    # ties broken by smallest row index (torch.topk semantics).
    col = tl.program_id(0)
    rows = tl.arange(0, ROWS)
    mask = rows < size
    # load full column; rows beyond size are masked
    vals = tl.load(x_ptr + rows * COLS + col, mask=mask, other=float('-inf'))
    # zero out the strict upper triangle (rows < col) to emulate torch.tril
    vals = tl.where(rows < col, 0.0, vals)
    alive = mask  # rows < size are valid entries
    for i in tl.range(0, k):
        cand = tl.where(alive, vals, float('-inf'))
        best = tl.max(cand, axis=0)
        is_best = (cand == best) & alive
        row_idx = tl.where(is_best, rows, 2147483647)
        win_row = tl.min(row_idx, axis=0)
        tl.store(out_ptr + i * COLS + col, best)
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
