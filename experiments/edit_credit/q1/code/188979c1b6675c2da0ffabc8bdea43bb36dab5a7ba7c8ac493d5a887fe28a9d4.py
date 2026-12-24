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
    # topk: find k largest values using iterative max with first-occurrence removal
    for kk in range(k):
        m = tl.max(col)
        tl.store(out_ptr + kk * n + j, m)
        # Find the first (min index) occurrence of m and remove it
        is_max = (col == m)
        min_idx = tl.min(tl.where(is_max, rows, BLOCK))
        col = tl.where(rows == min_idx, float('-inf'), col)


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
