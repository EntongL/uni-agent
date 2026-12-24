import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, n, k):
    # n=5, k=3, BLOCK=8 (next power of 2)
    # Each program handles one column j (0..4)
    j = tl.program_id(0)
    r = tl.arange(0, 8)

    # Load column j: x[row, j] for row in 0..4, pad with 0
    col = tl.load(x_ptr + r * n + j, mask=r < n, other=0.0)

    # Apply tril: for row < j, set to 0.0; for row >= j, keep col
    # For padding (row >= n), set to a very negative number
    NEG = -1e30
    tril_col = tl.where(r < n, tl.where(r >= j, col, 0.0), NEG)

    # Find top-k by repeated max extraction
    # We need to track which elements have been "used"
    # Use a work array that we modify
    work = tril_col

    for i in range(k):
        m = tl.max(work)
        tl.store(out_ptr + i * n + j, m)
        # Find the index of the first occurrence of m
        # Use: where work==m, use r; else use 999; then min
        idx = tl.where(work == m, r, 999)
        first = tl.min(idx)
        # Set that element to NEG so it won be selected again
        work = tl.where(r == first, NEG, work)

    # Zero out rows k..n-1 in the output column
    z = tl.arange(0, 8)
    tl.store(out_ptr + z * n + j, tl.zeros([8], dtype=tl.float32),
             mask=(z >= k) & (z < n))


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        n = x.shape[0]
        out = torch.zeros((self.k, n), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(n,)](x, out, n, self.k)
        return out
