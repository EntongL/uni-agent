import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim0_count_nonzero_kernel(
    X_ptr,        # pointer to input tensor (M, N) row-major
    OUT_ptr,      # pointer to output tensor (M,) int64
    M, N,
    BLOCK_M: tl.constexpr,   # >= M
    BLOCK_N: tl.constexpr,   # >= N
):
    """
    Compute softmax over dim=0 (rows) for each column,
    then count_nonzero over dim=1 (columns) for each row.

    After softmax over dim=0, every element is in (0,1), so count_nonzero
    over dim=1 is always N. But we compute it faithfully.

    Each program handles one row i. It loads the full column for each of
    the N columns to compute softmax, then counts nonzero across columns.

    Actually, a simpler approach: since softmax over dim=0 means each
    column is normalized independently, and softmax output is always in
    (0,1) (never exactly 0), count_nonzero over dim=1 is always N.

    But to be faithful and handle edge cases (e.g., if input has -inf),
    let's compute properly.

    For row i, we need softmax[i, j] for all j.
    softmax[i, j] = exp(x[i,j]) / sum_k exp(x[k,j]) for fixed j.

    So for a given row i, we need to compute for each column j:
      softmax[i,j] = exp(x[i,j] - max_k(x[k,j])) / sum_k(exp(x[k,j] - max_k(x[k,j])))

    This requires all M rows for each column. Let's do it per-row with
    a 2D tile.
    """
    row = tl.program_id(0)

    # We need to compute softmax over dim=0 for each column, then count nonzero
    # for this row across all columns.
    #
    # Approach: load the full (M, N) tile into registers, compute column-wise
    # softmax, then count nonzero for this row.
    #
    # But M and N might not fit in one tile. For the given shape (64, 128),
    # we can use BLOCK_M=64, BLOCK_N=128.

    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N

    # Load full (M, N) tile: x[r, c] at offset r*N + c
    tile = tl.load(X_ptr + rows[:, None] * N + cols[None, :],
                   mask=mask_m[:, None] & mask_n[None, :],
                   other=float('-inf'))

    # Column-wise softmax: max over rows (axis 0)
    col_max = tl.max(tile, axis=0)  # shape (BLOCK_N,)
    exp_tile = tl.exp(tile - col_max[None, :])
    col_sum = tl.sum(exp_tile, axis=0)  # shape (BLOCK_N,)
    softmax_tile = exp_tile / col_sum[None, :]

    # For this row, count nonzero across columns
    # Extract this row from the softmax tile
    # row is a scalar, so we use tl.where or just index
    # In Triton, we can't index with a runtime scalar directly.
    # Instead, use a mask: select the row where rows == row
    row_mask = (rows == row)  # shape (BLOCK_M,)
    # For each column, check if softmax[row, col] != 0
    # We need to extract row i from the tile.
    # Use: sum over rows of (softmax_tile * (rows == row)) gives us softmax[row, :]
    # But that's a sum, not a selection. Since only one row matches, it works.
    row_vals = tl.sum(softmax_tile * row_mask[:, None], axis=0)  # shape (BLOCK_N,)

    # Count nonzero
    nonzero = (row_vals != 0).to(tl.int64)
    count = tl.sum(nonzero, axis=0)

    tl.store(OUT_ptr + row, count)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int64, device=x.device)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        # Cap to reasonable sizes
        BLOCK_M = min(BLOCK_M, 256)
        BLOCK_N = min(BLOCK_N, 256)

        grid = (M,)
        _softmax_dim0_count_nonzero_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
