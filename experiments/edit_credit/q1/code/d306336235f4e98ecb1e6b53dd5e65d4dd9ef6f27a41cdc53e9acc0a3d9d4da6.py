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
    # Each program computes a BLOCK_M x BLOCK_N tile of the linear output,
    # then performs a row-wise argmax over the full N columns.
    pid = tl.program_id(0)
    num_n_blocks = N // BLOCK_N
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Accumulate y = x @ W^T + b over K
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :])
        # W is (N, K); we need W[offs_n, offs_k]
        w_tile = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Add bias (bias shape (N,))
    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # Row-wise argmax over full N. We only have a BLOCK_N slice per program,
    # so we need the global max across all n-blocks for each row.
    # Since each program handles a different n-block, we cannot directly
    # compute global argmax here. Instead, we launch one program per row
    # (BLOCK_M rows) and loop over all N columns.
    # Actually, let's restructure: one program per row, loop over N.
    # But we already have the tile. Let's use a different approach:
    # For small N (64), we can do it in one block.
    # Let's handle the general case by having each program handle one row
    # and loop over all columns.

    # Store partial results - but we need global argmax.
    # For this kernel, since we're doing argmax over dim=1 (N columns),
    # and each program only sees BLOCK_N columns, we need a two-pass or
    # single-row approach. Let's use single-row approach for correctness.
    # This kernel is only used when N <= BLOCK_N (single n-block).
    # For the general case, see _linear_argmax_row_kernel.

    # For the single-block case (N == BLOCK_N):
    row_max = tl.max(acc, axis=1)
    row_argmax = tl.argmax(acc, axis=1)
    tl.store(out_ptr + offs_m, row_argmax)


@triton.jit
def _linear_argmax_row_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per BLOCK_M rows. Each program computes the full row
    # (all N columns) by looping over N in BLOCK_N chunks, tracking the
    # running max and its index for argmax.
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)

    # We'll compute the full output row by row-tile, accumulating argmax.
    # For each row, we need max over all N columns.
    # Strategy: loop over n-blocks, compute y tile, track max.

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

        # Track running max and argmax
        tile_max = tl.max(acc, axis=1)
        tile_argmax = tl.argmax(acc, axis=1)
        # Update: where tile_max > best_val, update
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

        # Ensure contiguous
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        out = torch.empty(M, dtype=torch.int64, device=x.device)

        BLOCK_M = 16
        BLOCK_K = 32
        # Choose BLOCK_N to cover N if small, else tile
        BLOCK_N = max(16, triton.next_power_of_2(N))
        if BLOCK_N > 128:
            BLOCK_N = 128

        if N <= BLOCK_N:
            # Single n-block: each program handles BLOCK_M rows, full N
            grid = (triton.cdiv(M, BLOCK_M),)
            _linear_argmax_row_kernel[grid](
                x, w, b, out,
                M, N, K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )
        else:
            grid = (triton.cdiv(M, BLOCK_M),)
            _linear_argmax_row_kernel[grid](
                x, w, b, out,
                M, N, K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )

        return out
