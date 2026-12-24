import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, K, BLOCK: tl.constexpr):
    # M x M matrix, take top-K along dim 0 (columns), after tril
    # Each program handles one column
    col = tl.program_id(0)
    # load column with tril mask
    rows = tl.arange(0, BLOCK)
    mask = rows < M
    x = tl.load(X + rows * M + col, mask=mask, other=float('-inf'))
    # apply tril: keep only rows >= col
    tril_mask = rows >= col
    x = tl.where(tril_mask & mask, x, float('-inf'))
    # find top-K values: iteratively find max
    for i in range(K):
        val = tl.max(x)
        # store: position i in output column
        # output is K x M, row i, col
        tl.store(Out + i * M + col, val)
        # remove this max: set all occurrences of max to -inf
        # but only one occurrence (the first). Use argmax to find index
        idx = tl.argmax(x, axis=0)
        x = tl.where(rows == idx, float('-inf'), x)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        M = x.shape[0]
        out = torch.empty((self.k, M), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(M)
        _tril_topk_kernel[(M,)](x, out, M, self.k, BLOCK=BLOCK)
        return out
