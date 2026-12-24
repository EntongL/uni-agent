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

    # ---- bitonic sort, ascending (smallest first) ----
    # After ascending sort, the top K largest values are the last K lanes
    # (indices BLOCK_SIZE-K .. BLOCK_SIZE-1).  Pad lanes hold -inf and sort
    # to the front, so the top K real values sit exactly at the tail.
    vals = x
    LOG2: tl.constexpr = (
        (BLOCK_SIZE > 1) + (BLOCK_SIZE > 2) + (BLOCK_SIZE > 4) + (BLOCK_SIZE > 8)
        + (BLOCK_SIZE > 16) + (BLOCK_SIZE > 32) + (BLOCK_SIZE > 64) + (BLOCK_SIZE > 128)
        + (BLOCK_SIZE > 256) + (BLOCK_SIZE > 512) + (BLOCK_SIZE > 1024) + (BLOCK_SIZE > 2048)
    )
    stage = 0
    while stage < LOG2:
        ksize = 1 << (stage + 1)
        sub = 1 << stage
        i = 0
        while i < BLOCK_SIZE:
            offs2 = i + tl.arange(0, sub)
            a = tl.sum(tl.where(offs == offs2, vals, 0.0), axis=0)
            b = tl.sum(tl.where(offs == offs2 + sub, vals, 0.0), axis=0)
            lo = tl.minimum(a, b)
            hi = tl.maximum(a, b)
            # ascending bitonic merge
            a = tl.where((offs2 // sub) % 2 == 0, lo, hi)
            b = tl.where((offs2 // sub) % 2 == 0, hi, lo)
            vals = tl.where(offs == offs2, a, vals)
            vals = tl.where(offs == offs2 + sub, b, vals)
            i += ksize
        stage += 1

    # top K largest = lanes [BLOCK_SIZE-K, BLOCK_SIZE).
    lane = offs - (BLOCK_SIZE - K)
    store_mask = (lane >= 0) & (lane < K)
    tl.store(Y + lane * N + j, vals, mask=store_mask)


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
