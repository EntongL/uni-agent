import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_fused(
    X_ptr,
    OUT_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Single fused kernel: softmax over dim=0 then count_nonzero over dim=1.
    Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))
    Each program computes partial softmax for its tile and contributes to counts.

    Strategy:
    - Phase 1 (grid-wide): compute column max and column sum of exp via atomics
    - Phase 2: each program computes its tile's softmax values and counts nonzero

    We use a two-pass approach within the kernel using a workspace tensor.
    Actually, let's use a simpler approach: since M and N are small (64x128),
    each program can load the entire relevant data.

    Let's use grid = (cdiv(M, BLOCK_M),) and each program handles BLOCK_M rows.
    It loads the full column data for all N columns to compute softmax, then
    counts nonzero for its rows.
    """
    pid = tl.program_id(0)
    row_offsets = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_N)

    row_mask = row_offsets < M
    col_mask = col_offsets < N

    # We need to compute softmax over dim=0 (all M rows) for each column.
    # This requires all M values per column. We'll do it in a loop over row blocks.

    # Pass 1: find column max
    col_max = tl.full([BLOCK_N], float('-inf'), dtype=X_ptr.dtype.element_ty)
    for r_base in range(0, M, BLOCK_M):
        r = r_base + tl.arange(0, BLOCK_M)
        m2d = (r[:, None] < M) & col_mask[None, :]
        tile = tl.load(X_ptr + r[:, None] * N + col_offsets[None, :],
                       mask=m2d, other=float('-inf'))
        col_max = tl.maximum(col_max, tl.max(tile, axis=0))

    # Pass 2: compute column sum of exp(x - max)
    col_sum = tl.zeros([BLOCK_N], dtype=X_ptr.dtype.element_ty)
    for r_base in range(0, M, BLOCK_M):
        r = r_base + tl.arange(0, BLOCK_M)
        m2d = (r[:, None] < M) & col_mask[None, :]
        tile = tl.load(X_ptr + r[:, None] * N + col_offsets[None, :],
                       mask=m2d, other=float('-inf'))
        e = tl.exp(tile - col_max[None, :])
        col_sum = col_sum + tl.sum(e, axis=0)

    # Pass 3: for our BLOCK_M rows, compute softmax and count nonzero
    m2d = row_mask[:, None] & col_mask[None, :]
    tile = tl.load(X_ptr + row_offsets[:, None] * N + col_offsets[None, :],
                   mask=m2d, other=float('-inf'))
    e = tl.exp(tile - col_max[None, :])
    sm = e / col_sum[None, :]

    # Count nonzero per row
    nz_mask = (sm != 0.0) & col_mask[None, :]
    counts = tl.sum(nz_mask.to(tl.int32), axis=1)

    tl.store(OUT_ptr + row_offsets, counts.to(tl.int64), mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int64, device=x.device)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = min(triton.next_power_of_2(M), 64)

        grid = (triton.cdiv(M, BLOCK_M),)
        _softmax_count_fused[grid](x, out, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
