import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, N, K, BLOCK: tl.constexpr):
    # load full column-major tile: x is (N, N), we operate per column
    # Each program handles one column j
    j = tl.program_id(0)
    # load column j: x[i, j] for i in [0, N)
    i = tl.arange(0, BLOCK)
    mask = i < N
    col = tl.load(X + i * N + j, mask=mask, other=float('-inf'))
    # apply tril: keep only i >= j (lower triangle including diagonal)
    col = tl.where(i >= j, col, float('-inf'))
    # find top-K values in this column
    # We'll do iterative argmax K times
    for k in range(K):
        # find max value
        m = tl.max(col)
        # find index of max (first occurrence)
        idx = tl.argmax(col, axis=0)
        # store: output[k, j] = m
        tl.store(Out + k * N + j, m)
        # remove this element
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
