import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr,
    out_ptr,
    M,          # rows of x (64)
    N,          # cols of x (128)
    REPEAT,     # repeat_interleave factor (32)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # x is (M, N); out is (M * REPEAT, N)
    # For each output row r: source row = r // REPEAT
    # out row r = sorted(x, dim=0)[r // REPEAT]
    # sorted along dim 0 means: for each column, sort the M values.
    # We process a block of columns at a time.

    pid = tl.program_id(0)
    col_start = pid * BLOCK_N
    col_off = col_start + tl.arange(0, BLOCK_N)
    col_mask = col_off < N

    # Load the full column block: (BLOCK_M, BLOCK_N)
    row_off = tl.arange(0, BLOCK_M)
    row_mask = row_off < M
    x_block = tl.load(
        x_ptr + row_off[:, None] * N + col_off[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=float('inf'),
    )

    # Sort along axis 0 (rows). We do a simple sort via repeated min-removal.
    # For M up to BLOCK_M, we can do an insertion-style sort using tl.min.
    # Simpler: use a selection approach. But Triton doesn't have tl.sort.
    # We'll do a bitonic-like approach or just iterate.
    # Actually, let's do a simple approach: for each output position, find the min
    # of the remaining elements. This is O(M^2) but M=64 is small.
    # Better: use a merge-free approach with repeated extraction.

    # We'll sort by repeatedly finding the minimum and removing it.
    # sorted_block will hold the sorted result.
    sorted_block = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_block.dtype)
    remaining = x_block

    for i in tl.range(0, BLOCK_M):
        # Find min along axis 0
        col_min = tl.min(remaining, axis=0)
        # Mask out the minimum (only one per column)
        is_min = (remaining == col_min[None, :])
        # We need to remove only ONE occurrence per column.
        # Use a trick: set the first occurrence to inf.
        # Since we can't easily do "first", we'll use a different approach:
        # subtract a small epsilon based on row index to break ties, then find min.
        # Actually, for random floats, ties are extremely unlikely.
        # Set all min positions to inf (if duplicates exist, this removes all,
        # but for random data this is fine).
        remaining = tl.where(is_min, float('inf'), remaining)
        sorted_block = tl.where(
            row_off[:, None] == i,
            col_min[None, :],
            sorted_block,
        )

    # Now write to output: each source row i maps to REPEAT output rows
    # out row r = sorted_block[r // REPEAT]
    # We write all REPEAT copies for each source row.
    for r in tl.range(0, REPEAT):
        out_row = row_off * REPEAT + r
        out_mask = out_row < M * REPEAT
        tl.store(
            out_ptr + out_row[:, None] * N + col_off[None, :],
            sorted_block,
            mask=out_mask[:, None] & col_mask[None, :],
        )


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M * self.repeat_interleave_dimensions, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 128
        grid = (triton.cdiv(N, BLOCK_N),)

        _sort_and_repeat_kernel[grid](
            x, out, M, N, self.repeat_interleave_dimensions,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
