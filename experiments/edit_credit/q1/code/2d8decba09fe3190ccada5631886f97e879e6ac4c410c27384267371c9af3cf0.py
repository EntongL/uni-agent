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
    # valid entries: rows < size
    # rank of each entry = #entries strictly greater + #entries equal with lower row
    # greater[r] = sum over s of (val[s] > val[r])
    # For a column of up to `size` real entries, compute rank via outer compare.
    # val matrix V[ROWS], we want for each r: count of s with V[s]>V[r],
    #   plus count of s with V[s]==V[r] and s<r.
    # Only consider valid s (s < size).
    v = vals  # [ROWS]
    # greater: [ROWS, ROWS] -> for each r, count s valid with v[s] > v[r]
    gt = (v[:, None] > v[None, :]) & mask[:, None]  # [s, r]
    greater_cnt = tl.sum(gt.to(tl.int32), axis=0)  # [r]
    # equal with lower row: s < r and v[s]==v[r], s valid
    eq = (v[:, None] == v[None, :]) & mask[:, None] & (rows[:, None] < rows[None, :])
    eq_lower_cnt = tl.sum(eq.to(tl.int32), axis=0)  # [r]
    rank = greater_cnt + eq_lower_cnt  # [r], 0-based descending rank
    # store: for each r with rank < k, out[rank, col] = v[r]
    # do it via a loop over output slots to scatter
    for i in tl.range(0, k):
        # find the entry whose rank == i (there is exactly one)
        is_slot = (rank == i) & mask
        # value of that entry
        val_slot = tl.max(tl.where(is_slot, v, float('-inf')), axis=0)
        tl.store(out_ptr + i * COLS + col, val_slot)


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
