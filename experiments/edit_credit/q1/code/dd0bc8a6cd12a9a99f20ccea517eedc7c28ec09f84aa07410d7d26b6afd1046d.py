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
    vals = tl.load(x_ptr + rows * COLS + col, mask=mask, other=float('-inf'))
    vals = tl.where(rows < col, 0.0, vals)
    v = vals  # [ROWS]
    gt = (v[:, None] > v[None, :]) & mask[:, None]  # [s, r]
    greater_cnt = tl.sum(gt.to(tl.int32), axis=0)  # [r]
    eq = (v[:, None] == v[None, :]) & mask[:, None] & (rows[:, None] < rows[None, :])
    eq_lower_cnt = tl.sum(eq.to(tl.int32), axis=0)  # [r]
    rank = greater_cnt + eq_lower_cnt  # [r], 0-based descending rank
    for i in tl.range(0, k):
        is_slot = (rank == i) & mask
        val_slot = tl.max(tl.where(is_slot, v, float('-inf')), axis=0)
        tl.store(out_ptr + i * COLS + col, val_slot)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k
        size = matrix_size[0]
        self._rows_pow2 = 1 << (size - 1).bit_length()

    def forward(self, x):
        size = x.shape[0]
        out = torch.empty((self.k, size), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(size,)](x, out, size, self.k,
                                   ROWS=self._rows_pow2, COLS=size)
        return out
