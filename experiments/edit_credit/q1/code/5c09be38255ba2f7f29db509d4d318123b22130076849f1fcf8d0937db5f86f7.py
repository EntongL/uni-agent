import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(
    x_ptr,
    out_ptr,
    M,  # number of rows in input (64)
    N,  # number of columns (128)
    R,  # repeat_interleave factor (32)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles a tile of columns [col_start, col_start+BLOCK_N)
    # For each column, we load the M values, sort them, then write R copies
    # of each sorted value into the output.
    col_start = tl.program_id(0) * BLOCK_N
    col_offs = col_start + tl.arange(0, BLOCK_N)
    col_mask = col_offs < N

    # Load the column block: shape (BLOCK_M, BLOCK_N)
    row_offs = tl.arange(0, BLOCK_M)
    row_mask = row_offs < M
    mask = row_mask[:, None] & col_mask[None, :]

    x = tl.load(x_ptr + row_offs[:, None] * N + col_offs[None, :], mask=mask, other=float('inf'))

    # Sort along the row dimension (dim=0) for each column.
    # tl.sort sorts along the last axis by default, so we transpose.
    x_t = tl.trans(x)  # (BLOCK_N, BLOCK_M)
    x_sorted = tl.sort(x_t)  # (BLOCK_N, BLOCK_M) sorted ascending along last axis
    x_sorted = tl.trans(x_sorted)  # (BLOCK_M, BLOCK_N)

    # Now write out: for each sorted row i (0..M-1), write R copies
    # Output row = i * R + k for k in 0..R-1
    # Output shape: (M * R, N)
    # We write R rows at a time. Loop over output row groups.
    for i in range(0, M):
        # x_sorted[i, :] is the i-th smallest value for each column
        vals = tl.sum(tl.where(row_offs == i, x_sorted, 0.0), axis=0)  # (BLOCK_N,)
        # Write R copies
        for k in tl.range(0, R):
            out_row = i * R + k
            tl.store(
                out_ptr + out_row * N + col_offs,
                vals,
                mask=col_mask,
            )


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), device=x.device, dtype=x.dtype)

        BLOCK_N = 128
        BLOCK_M = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _sort_repeat_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
