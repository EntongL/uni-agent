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
    col = tl.load(X + i * N + j, mask=mask, other=0.0)
    # Apply tril: upper triangle (i < j) becomes 0
    col = tl.where(i >= j, col, 0.0)
    # Find top-K values in this column via iterative argmax
    for k in range(K):
        m = tl.max(col)
        idx = tl.argmax(col, axis=0)
        tl.store(Out + k * N + j, m)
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
