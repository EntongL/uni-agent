import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, n, k, BLOCK: tl.constexpr):
    # x is (n, n) row-major. Apply tril (zero out upper triangle),
    # then take topk along dim=0 (columns), producing (k, n).
    # Each program handles one column j.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    mask = rows < n
    col = tl.load(x_ptr + rows * n + j, mask=mask, other=0.0)
    # apply tril: keep only i >= j (lower triangle incl diagonal), else 0
    col = tl.where(rows >= j, col, 0.0)

    # For each row r, compute its rank in the column.
    # rank[r] = number of elements that are "greater" than col[r]
    # "greater" means: col[s] > col[r], OR (col[s] == col[r] AND s < r)
    # This matches torch.topk tie-breaking (lower index wins for equal values)
    # An element is in top-k if its rank < k.
    # Then we need to output them in descending order.

    # Compute rank for each element
    # For element at row r: count s where (col[s] > col[r]) or (col[s] == col[r] and s < r)
    # We can compute this as: for each pair (r, s), check if s "beats" r
    # beats[r,s] = (col[s] > col[r]) or (col[s] == col[r] and s < r)
    # rank[r] = sum_s beats[r,s]

    # Use outer comparison
    # col_expanded: [BLOCK, 1] vs [1, BLOCK]
    col_r = col[:, tl.newaxis]  # [BLOCK, 1]
    col_s = col[tl.newaxis, :]  # [1, BLOCK]
    rows_r = rows[:, tl.newaxis]  # [BLOCK, 1]
    rows_s = rows[tl.newaxis, :]  # [1, BLOCK]

    # s beats r if: col[s] > col[r] OR (col[s] == col[r] AND s < r)
    # But we only care about valid rows (s < n)
    valid_s = (rows_s < n).to(tl.float32)
    beats = ((col_s > col_r) | ((col_s == col_r) & (rows_s < rows_r))) * valid_s
    # rank[r] = sum over s of beats[r, s]
    rank = tl.sum(beats, axis=1)  # [BLOCK]

    # Element r is in top-k if rank[r] < k
    in_topk = (rank < k).to(tl.float32) * mask.to(tl.float32)

    # Now we need to output in descending order.
    # For output position kk (0-indexed), we want the element with rank == kk.
    for kk in range(k):
        # Find the row where rank == kk
        is_kk = (rank == kk) & mask
        # There should be exactly one such row
        val = tl.sum(tl.where(is_kk, col, 0.0))
        tl.store(out_ptr + kk * n + j, val)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty((self.k, n), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n)
        _tril_topk_kernel[(n,)](x, out, n, self.k, BLOCK=BLOCK)
        return out
