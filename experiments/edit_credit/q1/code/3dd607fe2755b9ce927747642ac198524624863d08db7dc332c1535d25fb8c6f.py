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
    # Load column j, padding with -inf for out-of-bounds
    col = tl.load(x_ptr + rows * n + j, mask=mask, other=float('-inf'))
    # apply tril: for valid rows, keep if i >= j else 0.0
    # For invalid rows (padding), keep -inf
    col = tl.where(mask, tl.where(rows >= j, col, 0.0), float('-inf'))

    # Iterative top-k extraction
    removed = tl.zeros([BLOCK], dtype=tl.int32)
    for kk in range(k):
        # Mask out already-removed elements
        active = tl.where(removed == 0, col, float('-inf'))
        m = tl.max(active)
        tl.store(out_ptr + kk * n + j, m)
        # Find smallest row index where active == m
        candidates = tl.where((active == m) & (removed == 0), rows, BLOCK)
        min_row = tl.min(candidates)
        removed = tl.where(rows == min_row, 1, removed)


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
