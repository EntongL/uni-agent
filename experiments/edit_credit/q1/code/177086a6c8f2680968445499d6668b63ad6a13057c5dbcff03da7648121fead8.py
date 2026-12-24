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
    # One program per BLOCK_M rows.
    # Computes y = x @ W^T + b for all N columns (looping in BLOCK_N chunks),
    # tracking the running max value and its column index for argmax.
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)

    best_val = tl.full((BLOCK_M,), float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros((BLOCK_M,), dtype=tl.int32)

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        # Compute y[:, n0:n0+BLOCK_N] = x @ W[offs_n, :].T + b[offs_n]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :])
            w_tile = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
            acc += tl.dot(x_tile, tl.trans(w_tile))
        bias = tl.load(b_ptr + offs_n)
        acc += bias[None, :]

        # Manual argmax: find index of max in each row of the tile
        # Use comparison to find max value, then find first index matching it
        tile_max = tl.max(acc, axis=1)  # (BLOCK_M,)
        # For argmax, we need the column index of the max value
        # Create a mask where acc == tile_max, then find the first such index
        # We use: for each column j, check if acc[m,j] is the max and all
        # previous columns are less than or equal. Simpler: use a trick with
        # large negative values for non-max entries and find max index.
        # Actually, let's use a different approach:
        # Multiply by column index and use a reduction.
        # For each row, the argmax is the column index j that maximizes acc.
        # We can compute: for each column j, if acc[m,j] == tile_max[m], candidate j.
        # Take the minimum such j (first occurrence).
        # Trick: set non-max entries to a very large index, max entries to their index.
        col_idx = tl.arange(0, BLOCK_N)  # (BLOCK_N,)
        # mask: (BLOCK_M, BLOCK_N) - True where acc equals the row max
        is_max = (acc == tile_max[:, None])
        # For non-max positions, set index to BLOCK_N (larger than any valid index)
        # For max positions, set index to the column index
        # Then take min along axis=1 to get the first (smallest) max index
        idx = tl.where(is_max, col_idx[None, :], BLOCK_N)  # (BLOCK_M, BLOCK_N)
        tile_argmax = tl.min(idx, axis=1)  # (BLOCK_M,)

        # Update running best
        update = tile_max > best_val
        best_val = tl.where(update, tile_max, best_val)
        best_idx = tl.where(update, n0 + tile_argmax, best_idx)

    tl.store(out_ptr + offs_m, best_idx)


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

        BLOCK_M = 16
        BLOCK_K = 32
        BLOCK_N = max(16, triton.next_power_of_2(N))
        if BLOCK_N > 128:
            BLOCK_N = 128

        grid = (triton.cdiv(M, BLOCK_M),)
        _linear_argmax_kernel[grid](
            x, w, b, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
