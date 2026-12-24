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
    # load column j of x: rows i in [0, n)
    rows = tl.arange(0, BLOCK)
    mask = rows < n
    col = tl.load(x_ptr + rows * n + j, mask=mask, other=0.0)
    # apply tril: keep only i >= j (lower triangle incl diagonal)
    col = tl.where(rows >= j, col, 0.0)
    # topk along this column: find the k largest values
    # iterate k times, each time pick max and mask it out
    for kk in range(k):
        m = tl.max(col)
        # store: out[kk, j] = m
        tl.store(out_ptr + kk * n + j, m)
        # mask out the (first) occurrence of the max
        col = tl.where(col == m, float('-inf'), col)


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
