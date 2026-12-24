import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, N, K, M: tl.constexpr):
    j = tl.program_id(0)
    i = tl.arange(0, M)
    mask = (i >= j) & (i < M)
    vals = tl.load(x_ptr + i * N + j, mask=mask, other=float('-inf'))
    for r in tl.range(0, K):
        m = tl.max(vals)
        idx = tl.argmax(vals, axis=0)
        tl.store(out_ptr + r * N + j, m)
        vals = tl.where(i == idx, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((self.k, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(N,)](x, out, N, self.k, M=M)
        return out
