import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(X, Out, N, I, J, K,
                        BLOCK_N: tl.constexpr, BLOCK_I: tl.constexpr,
                        BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr):
    # X shape: (N, I, J, K); reduce max over dim=1 (I), keepdim -> (N,1,J,K)
    n = tl.program_id(0)
    jk = tl.program_id(1)
    # total J*K elements per (n, jk) slice; jk indexes over J*K grid
    # We'll handle one (n, j) row across K, and grid over J as well.
    # Simpler: grid over (N * J) programs, each handles a K chunk loop.
    # Here program_id(1) indexes over J.
    j = jk
    # accumulate max over I for this (n, j, :) K-vector
    # K is 1024, load in blocks
    k_off = tl.arange(0, BLOCK_K)
    # result buffer for this (n,j) across K
    # We need max over I dimension. Load tile (BLOCK_I, BLOCK_K)
    i_off = tl.arange(0, BLOCK_I)
    # full I loop
    acc = tl.full([BLOCK_K], float('-inf'), dtype=tl.float32)
    for i0 in range(0, I, BLOCK_I):
        # load (BLOCK_I, BLOCK_K)
        x = tl.load(X + (n * I + (i0 + i_off)) * J * K + j * K + k_off)
        m = tl.max(x, axis=0)  # (BLOCK_K,)
        acc = tl.maximum(acc, m)
    # sigmoid
    y = tl.sigmoid(acc)
    # store to Out at (n, 0, j, :)
    tl.store(Out + (n * 1 + 0) * J * K + j * K + k_off, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, I, J, K = x.shape
        out = torch.empty((N, 1, J, K), dtype=x.dtype, device=x.device)
        BLOCK_K = 1024
        BLOCK_I = 32
        grid = (N, J)
        _max_sigmoid_kernel[grid](
            x, out, N, I, J, K,
            BLOCK_N=1, BLOCK_I=BLOCK_I, BLOCK_J=1, BLOCK_K=BLOCK_K,
        )
        return out
