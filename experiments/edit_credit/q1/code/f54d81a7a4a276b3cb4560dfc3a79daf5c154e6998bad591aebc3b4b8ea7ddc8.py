import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K, BLOCK: tl.constexpr):
    # Each program handles one column j
    j = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    mask = i < N
    # Load column j: x[i, j]
    col = tl.load(X + i * N + j, mask=mask, other=float('-inf'))
    # Apply tril: upper triangle (i < j) becomes 0
    col = tl.where((i >= j) & mask, col, 0.0)
    # For positions beyond N, set to -inf so they don't interfere
    col = tl.where(mask, col, float('-inf'))

    # Extract top-K via iterative max, matching torch.topk behavior
    # torch.topk returns values in descending order
    for k in range(K):
        m = tl.max(col)
        # Store the k-th largest value
        tl.store(Out + k * N + j, m)
        # Remove ONE occurrence of the max (first occurrence to match torch)
        # Use argmax to find first occurrence
        idx = tl.argmax(col, axis=0)
        col = tl.where(i == idx, float('-inf'), col)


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
