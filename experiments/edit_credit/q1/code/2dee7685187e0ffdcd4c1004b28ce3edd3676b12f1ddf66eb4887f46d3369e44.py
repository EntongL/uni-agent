import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, N: tl.constexpr, K: tl.constexpr, neg_inf):
    # x is N x N, row-major. Apply tril then topk along dim=0 (columns).
    # out is K x N.
    # Each program handles one column j.
    j = tl.program_id(0)
    i = tl.arange(0, N)
    col = tl.load(x_ptr + i * N + j)
    # tril: keep i >= j (lower triangle including diagonal)
    mask = i >= j
    col = tl.where(mask, col, neg_inf)
    # topk along this column: select K largest values (descending)
    for r in tl.range(0, K):
        m = tl.max(col)
        idx = tl.argmax(col, axis=0)
        tl.store(out_ptr + r * N + j, m)
        col = tl.where(i == idx, neg_inf, col)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty((self.k, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(N,)](x, out, N=N, K=self.k, neg_inf=float('-inf'))
        return out
