import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    repeat,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    col_off = col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    col_mask = col_off < cols

    # Load the entire column of length `rows`
    x = tl.load(x_ptr + tl.arange(0, rows) * cols + col_off,
                mask=col_mask[None, :], other=float('inf'))

    # In-place sort of the column (ascending) via iterative selection
    for i in tl.range(0, rows):
        idx = tl.arange(0, rows)
        # value at position i
        v_i = tl.sum(tl.where(idx == i, x, 0.0), axis=0)
        # find index of min in positions >= i
        ge_mask = (idx >= i) & (col_mask)
        masked = tl.where(ge_mask, x, float('inf'))
        m = tl.min(masked, axis=0)
        # index of that min (first occurrence)
        eq = (masked == m) & ge_mask
        j = tl.sum(tl.where(eq, idx, 0), axis=0)
        # swap values at i and j
        x = tl.where(idx == i, m, x)
        if j != i:
            v_j = tl.sum(tl.where(idx == j, x, 0.0), axis=0)
            x = tl.where(idx == j, v_i, x)

    # x is now sorted ascending along rows for this column
    # Output: each row r is repeated `repeat` times
    # out row = r * repeat + k for k in [0, repeat)
    # We write all `repeat` copies of each sorted row into output.
    # Total output rows = rows * repeat
    # For this program, write rows where (out_row // repeat) == row
    # i.e. out_row in [row*repeat, (row+1)*repeat)
    out_rows = row * repeat + tl.arange(0, repeat)
    tl.store(
        out_ptr + out_rows[:, None] * cols + col_off[None, :],
        tl.broadcast_to(x[row:row + 1, :], (repeat, BLOCK_COLS)),
        mask=col_mask[None, :],
    )


def _sort_repeat_interleave(x, repeat):
    rows, cols = x.shape
    out = torch.empty((rows * repeat, cols), dtype=x.dtype, device=x.device)

    BLOCK_COLS = 32
    grid = (rows, triton.cdiv(cols, BLOCK_COLS))
    _sort_repeat_interleave_kernel[grid](
        x, out, rows, cols, repeat,
        BLOCK_ROWS=rows,
        BLOCK_COLS=BLOCK_COLS,
        num_warps=4,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        return _sort_repeat_interleave(x, self.repeat_interleave_dimensions)
