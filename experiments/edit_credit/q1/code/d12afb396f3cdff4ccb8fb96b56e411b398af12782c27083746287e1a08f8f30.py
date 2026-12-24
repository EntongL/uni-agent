import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, N: tl.constexpr, k: tl.constexpr):
    j = tl.program_id(0)
    rows = tl.arange(0, N)
    col_vals = tl.load(x_ptr + rows * N + j)
    # torch.tril sets above-diagonal entries to 0
    mask = rows >= j
    col_vals = tl.where(mask, col_vals, 0.0)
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
