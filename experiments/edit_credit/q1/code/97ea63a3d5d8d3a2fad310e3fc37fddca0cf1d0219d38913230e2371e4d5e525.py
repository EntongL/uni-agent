import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, N, C, R,
                         BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    # pid maps to a column block
    c0 = pid * BLOCK_C
    c_mask = c0 + tl.arange(0, BLOCK_C) < C

    # Load the whole column block: shape (N, BLOCK_C)
    rows = tl.arange(0, BLOCK_N)
    x_ptrs = x_ptr + rows[:, None] * C + (c0 + tl.arange(0, BLOCK_C))[None, :]
    x = tl.load(x_ptrs, mask=(rows[:, None] < N) & c_mask[None, :], other=float('inf'))

    # Sort along dim 0 (rows). We sort each column independently.
    # Use a simple approach: for each column, we need sorted values.
    # Since N is small (64), we can do a full sort via repeated min extraction.
    # But Triton doesn't have a direct sort. Use the "argmin loop" approach.
    # Actually, let's use a different strategy: sort via tl.sort if available,
    # otherwise do insertion-sort-like via repeated reductions.

    # Strategy: for each output row r in 0..N-1, find the r-th smallest value
    # in each column. We do this by iteratively finding the min of the remaining.
    # For N=64, this is 64 iterations of finding min over up to 64 elements.

    # Alternative: use a bitonic-sort-like approach or just do it with a loop.
    # Let's use the iterative min-removal approach.
    # Keep a copy of x and a "used" mask.
    x_remaining = x  # (BLOCK_N, BLOCK_C)
    used = tl.zeros((BLOCK_N, BLOCK_C), dtype=tl.int32)

    for r in range(N):
        # Find min of remaining (unused) elements in each column
        masked = tl.where(used == 0, x_remaining, float('inf'))
        col_min = tl.min(masked, axis=0)  # (BLOCK_C,)
        # Store: repeat_interleave means each sorted element r is written R times
        # Output row for sorted position r: r * R + [0..R-1]
        out_rows = r * R + tl.arange(0, BLOCK_C)  # This is wrong, R is scalar
        # Actually output row index: for sorted position r, write to rows r*R .. r*R+R-1
        # We write R rows, each with the same value col_min
        for k in range(R):
            out_row = r * R + k
            if out_row < N * R:
                tl.store(out_ptr + out_row * C + (c0 + tl.arange(0, BLOCK_C)),
                         col_min, mask=c_mask)
        # Mark the min element as used
        # Find which row had the min (first occurrence)
        is_min = (x_remaining == col_min[None, :]) & (used == 0)
        # Only mark the first occurrence: use row index
        row_idx = tl.arange(0, BLOCK_N)
        first_min_row = tl.min(tl.where(is_min, row_idx[:, None], BLOCK_N), axis=0)
        used = tl.where(row_idx[:, None] == first_min_row[None, :], 1, used)


@triton.jit
def _sort_repeat_kernel_v2(x_ptr, out_ptr, N, C, R,
                           BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    c0 = pid * BLOCK_C
    c_mask = c0 + tl.arange(0, BLOCK_C) < C

    rows = tl.arange(0, BLOCK_N)
    x_ptrs = x_ptr + rows[:, None] * C + (c0 + tl.arange(0, BLOCK_C))[None, :]
    x = tl.load(x_ptrs, mask=(rows[:, None] < N) & c_mask[None, :], other=float('inf'))

    # Iterative min extraction to sort each column
    x_remaining = x
    used = tl.zeros((BLOCK_N, BLOCK_C), dtype=tl.int32)
    row_idx = tl.arange(0, BLOCK_N)

    for r in range(N):
        masked = tl.where(used == 0, x_remaining, float('inf'))
        col_min = tl.min(masked, axis=0)
        # Write R copies
        for k in range(R):
            out_row = r * R + k
            tl.store(out_ptr + out_row * C + (c0 + tl.arange(0, BLOCK_C)),
                     col_min, mask=c_mask)
        # Mark first min as used
        is_min = (x_remaining == col_min[None, :]) & (used == 0)
        first_min_row = tl.min(tl.where(is_min, row_idx[:, None], BLOCK_N), axis=0)
        used = tl.where(row_idx[:, None] == first_min_row[None, :], 1, used)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        N, C = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)

        BLOCK_C = 128
        grid = (C // BLOCK_C,)
        _sort_repeat_kernel_v2[grid](
            x, out, N, C, R,
            BLOCK_N=N, BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out
