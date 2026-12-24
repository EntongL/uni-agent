import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(
    x_ptr, out_ptr,
    N, k,
    NEG_INF: tl.constexpr = float('-inf'),
):
    # x is (N, N). We keep lower triangular (row >= col).
    # Then top-k along dim 0 (columns) for each column.
    # For each column j, collect x[i][j] for i >= j, find top k values.
    # Output is (k, N).
    #
    # We process one column per program.
    j = tl.program_id(0)
    # Load the column j, rows 0..N-1, mask out upper triangle (row < col)
    rows = tl.arange(0, N)
    col_vals = tl.load(x_ptr + rows * N + j, mask=rows >= j, other=NEG_INF)
    # Now find top-k of col_vals.
    # We'll do iterative argmax k times.
    work = col_vals
    for idx in tl.range(k):
        m = tl.max(work)
        pos = tl.argmax(work, 0)
        # store into out[idx, j]
        tl.store(out_ptr + idx * N + j, m)
        # mask out the max element
        work = tl.where(rows == pos, NEG_INF, work)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        N = x.shape[0]
        out = torch.empty((self.k, N), dtype=x.dtype, device=x.device)
        _tril_topk_kernel[(N,)](x, out, N, self.k)
        return out
