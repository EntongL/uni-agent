import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, M, N, K):
    # x is (M, N); apply tril (keep row >= col), then topk along dim=0 (rows)
    # result shape (K, N); for each column j, pick K largest values among rows i>=j
    # grid over columns
    j = tl.program_id(0)
    # gather column j values for rows i in [j, M)
    # load full column with mask
    i = tl.arange(0, M)
    mask = (i >= j) & (i < M)
    vals = tl.load(x_ptr + i * N + j, mask=mask, other=float('-inf'))
    # we need top K largest among these M values (rows i>=j)
    # do iterative argmax K times
    for _ in range(K):
        m = tl.max(vals)
        idx = tl.argmax(vals, axis=0)
        out_ptr + _ * N + j  # placeholder
        tl.store(out_ptr + _ * N + j, m)
        # remove this element
        vals = tl.where(i == idx, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((self.k, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(N,)](x, out, M, N, self.k)
        return out
