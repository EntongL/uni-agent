import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, N, k):
    # x is N x N (row-major). Apply tril, then topk along dim=0 (columns).
    # Result shape: (k, N). out[i, j] = i-th largest value in column j of tril(x).
    # Each program handles one column j.
    j = tl.program_id(0)
    rows = tl.arange(0, N)
    col_vals = tl.load(x_ptr + rows * N + j)
    mask = rows >= j
    col_vals = tl.where(mask, col_vals, float('-inf'))
    work = col_vals
    for i in range(k):
        max_val = tl.max(work)
        max_idx = tl.argmax(work, axis=0)
        tl.store(out_ptr + i * N + j, max_val)
        work = tl.where(rows == max_idx, float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        N = x.shape[0]
        out = torch.empty((self.k, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(N,)](x, out, N, self.k)
        return out
