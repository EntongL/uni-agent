import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_column_kernel(X, Y,
                             N, K,
                             BLOCK_SIZE: tl.constexpr):
    # One program per column j.  We need the K largest values of the
    # column after applying tril(diagonal=0)  (zero out rows i < j).
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    valid = offs < N

    x = tl.load(X + offs * N + j, mask=valid, other=float("-inf"))
    x = tl.where(offs < j, 0.0, x)

    # Select the K largest values one at a time.  After each selection the
    # winning lane is masked to -inf so it cannot be picked again.
    r = 0
    while r < K:
        v = tl.max(x, axis=0)
        idx = tl.argmax(x, axis=0)
        tl.store(Y + r * N + j, v)
        x = tl.where(offs == idx, float("-inf"), x)
        r += 1


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        N = x.shape[0]
        K = self.k
        x = x.contiguous()
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        if N >= 2:
            BLOCK_SIZE = triton.next_power_of_2(N)
        else:
            BLOCK_SIZE = 2
        _tril_topk_column_kernel[(N,)](x, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
