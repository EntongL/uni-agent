import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, K, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    mask = rows < M
    x = tl.load(X + rows * M + col, mask=mask, other=float('-inf'))
    # torch.tril: upper triangle (row < col) becomes 0; padding stays -inf
    tril_mask = (rows >= col) & mask
    is_padding = ~mask
    x = tl.where(tril_mask, x, tl.where(is_padding, float('-inf'), 0.0))
    for i in range(K):
        val = tl.max(x)
        tl.store(Out + i * M + col, val)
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
