import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_argmax_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per row.
    # Computes y[m, :] = x[m, :] @ W^T + b for all N columns,
    # then finds argmax over N.
    pid = tl.program_id(0)
    m = pid

    # Load x[m, :] as (BLOCK_K,) chunks and accumulate dot with each W row
    # y[m, n] = sum_k x[m, k] * w[n, k] + b[n]
    # We loop over n in BLOCK_N chunks, and within each chunk loop over k.

    best_val = float('-inf')
    best_idx = 0

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        # acc[n] = sum_k x[m, k] * w[n, k]
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_val = tl.load(x_ptr + m * K + offs_k)  # (BLOCK_K,)
            w_tile = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])  # (BLOCK_N, BLOCK_K)
            acc += tl.sum(w_tile * x_val[None, :], axis=1)
        bias = tl.load(b_ptr + offs_n)
        acc += bias

        # Find max and its index in this tile
        tile_max = tl.max(acc)
        col_idx = tl.arange(0, BLOCK_N)
        is_max = (acc == tile_max)
        idx = tl.where(is_max, col_idx, BLOCK_N)
        tile_argmax = tl.min(idx)

        if tile_max > best_val:
            best_val = tile_max
            best_idx = n0 + tile_argmax

    tl.store(out_ptr + m, best_idx)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        out = torch.empty(M, dtype=torch.int64, device=x.device)

        BLOCK_N = max(16, triton.next_power_of_2(N))
        if BLOCK_N > 128:
            BLOCK_N = 128
        BLOCK_K = 32

        grid = (M,)
        _linear_argmax_kernel[grid](
            x, w, b, out,
            M, N, K,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
