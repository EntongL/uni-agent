import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N, R,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (M, N). Sort along dim 0 (rows), then repeat_interleave along dim 0 by R.
    # Output is (M*R, N).
    # For each output column j, we need the sorted values of column j,
    # each repeated R times.
    #
    # Strategy: one program handles a block of columns. For each column,
    # load all M values, sort them, and write R copies.
    col = tl.program_id(0)
    j = col * BLOCK_N + tl.arange(0, BLOCK_N)
    j_mask = j < N

    # Load the column block: (BLOCK_M, BLOCK_N) but we need M values per column.
    # M may be larger than BLOCK_M; loop over rows.
    # We'll collect all M values for each column, sort, and scatter.
    #
    # Since M=64 in the reference, we can load the full column at once if BLOCK_M >= M.
    # Use a loop to be safe for general M.
    #
    # For simplicity and correctness, load the entire column (M values) per column.
    # We process BLOCK_N columns at a time.
    #
    # Load: for each column j, values x[0..M-1, j]
    # We'll do this in a loop over row tiles.
    #
    # Actually, let's just load the full column since M is small (64).
    # Load (M, BLOCK_N) tile.
    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < M
    x_tile = tl.load(x_ptr + rows[:, None] * N + j[None, :],
                     mask=row_mask[:, None] & j_mask[None, :],
                     other=float('inf'))
    # x_tile shape: (BLOCK_M, BLOCK_N), with padding = inf for rows >= M

    # Sort along axis 0 (rows) for each column
    sorted_tile = tl.sort(x_tile, dim=0)
    # sorted_tile shape: (BLOCK_M, BLOCK_N), sorted ascending along rows

    # Now write: for each original row i (0..M-1) and repeat r (0..R-1),
    # output row = i * R + r, column j gets sorted_tile[i, j]
    # Output shape: (M*R, N)
    # We write in tiles of (BLOCK_M * R) rows.
    # For row i in 0..M-1, the R copies go to rows i*R .. i*R+R-1.
    #
    # Loop over i in steps, write R rows each.
    for i in range(0, M):
        val = tl.sum(tl.where(rows == i, sorted_tile, 0.0), axis=0)
        # val shape: (BLOCK_N,)
        for r in range(0, R):
            out_row = i * R + r
            tl.store(out_ptr + out_row * N + j, val, mask=j_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _sort_and_repeat_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=M, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
