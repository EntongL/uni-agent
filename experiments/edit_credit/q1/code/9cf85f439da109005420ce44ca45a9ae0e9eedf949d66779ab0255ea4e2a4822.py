import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, N: tl.constexpr, K: tl.constexpr):
    j = tl.arange(0, N)
    i = tl.arange(0, N)
    # Load full matrix, then set upper triangle to 0 (torch.tril behavior)
    raw = tl.load(x_ptr + i[:, None] * N + j[None, :])
    vals = tl.where(i[:, None] >= j[None, :], raw, 0.0)
    for r in range(K):
        m = tl.max(vals, axis=0)
        idx = tl.argmax(vals, axis=0)
        tl.store(out_ptr + r * N + j, m)
        sel = (i[:, None] == idx[None, :])
        vals = tl.where(sel, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty((self.k, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(1,)](x, out, N=N, K=self.k)
        return out
