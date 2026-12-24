import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_column_kernel(X, Y,
                             N, K,
                             BLOCK_SIZE: tl.constexpr):
    # One program per column j.
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    col_mask = offs < N

    # Load column j (shape [BLOCK_SIZE]) and apply tril(diagonal=0).
    x = tl.load(X + offs * N + j, mask=col_mask, other=float("-inf"))
    x = tl.where(offs < j, 0.0, x)

    # ---- bitonic sort, descending (largest first) ----
    vals = x
    LOG2: tl.constexpr = tl.log2(BLOCK_SIZE)
    stage = 0
    while stage < LOG2:
        ksize = tl.exp2(stage + 1)
        sub = tl.exp2(stage)
        i = 0
        while i < BLOCK_SIZE:
            offs2 = i + tl.arange(0, sub)
            a = tl.sum(tl.where(offs == offs2, vals, 0.0), axis=0)
            b = tl.sum(tl.where(offs == offs2 + sub, vals, 0.0), axis=0)
            lo = tl.minimum(a, b)
            hi = tl.maximum(a, b)
            # ascending bitonic merge
            a = tl.where((offs2 // sub) % 2 == 0, hi, lo)
            b = tl.where((offs2 // sub) % 2 == 0, lo, hi)
            vals = tl.where(offs == offs2, a, vals)
            vals = tl.where(offs == offs2 + sub, b, vals)
            i += ksize
        stage += 1

    # Take top K (largest = first K in descending order).
    store_mask = (offs < K) & (offs < N)
    tl.store(Y + offs * N + j, vals, mask=store_mask)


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
        BLOCK_SIZE = triton.next_power_of_2(max(N, K, 2))
        _tril_topk_column_kernel[(N,)](x, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
