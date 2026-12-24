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
    # Each program handles a column block. We load the whole column block
    # (rows x BLOCK_COLS), sort along the row dimension, then write each
    # row repeated `repeat` times.
    col_off = tl.program_id(0) * BLOCK_COLS
    col_idx = col_off + tl.arange(0, BLOCK_COLS)
    col_mask = col_idx < cols

    # Load all rows for this column block
    row_idx = tl.arange(0, BLOCK_ROWS)
    row_mask = row_idx < rows
    vals = tl.load(x_ptr + row_idx[:, None] * cols + col_idx[None, :],
                   mask=row_mask[:, None] & col_mask[None, :],
                   other=0.0)

    # Sort along axis 0 (rows) using a simple insertion-sort / selection approach.
    # We do a bitonic-free simple sort: repeatedly find min via tl.min and scatter.
    # For small rows (64) this is fine.
    # Use a simple O(n^2) selection sort in-register.
    # Represent as 2D tensor [BLOCK_ROWS, BLOCK_COLS].
    # We'll do selection sort: for i in range(rows): find argmin of vals[i:], swap.
    # Triton doesn't support dynamic loops over tensor elements easily, so use
    # a fixed unrolled approach via tl.where with a comparison matrix.
    #
    # Alternative: use tl.sort if available.
    sorted_vals = tl.sort(vals, dim=0)

    # Now write: output row r (0..rows*repeat-1) corresponds to sorted row r//repeat
    # out has rows*repeat rows, same cols
    out_row = tl.arange(0, BLOCK_ROWS * repeat)
    src_row = out_row // repeat
    src_mask = src_row < rows
    out_vals = tl.load(
        x_ptr + 0,  # placeholder, we actually gather from sorted_vals
    )
    # Gather from sorted_vals: for each out_row, take sorted_vals[src_row, col]
    # We need to index sorted_vals by src_row. Since sorted_vals is a register
    # tensor of shape [BLOCK_ROWS, BLOCK_COLS], we can't index dynamically.
    # Instead, write in a loop over repeat groups.
    # For each source row s (0..rows-1), write to out rows s*repeat .. s*repeat+repeat-1
    # We'll do this by iterating with a static range.
    # Since repeat is a runtime value, use a while loop.
    s = 0
    while s < rows:
        # gather row s from sorted_vals
        # Use tl.where to select: row s of sorted_vals
        # sorted_vals has shape [BLOCK_ROWS, BLOCK_COLS]
        # Select where row_idx == s
        row_sel = (row_idx == s).to(vals.dtype)
        # This gives [BLOCK_ROWS, 1], broadcast to [BLOCK_ROWS, BLOCK_COLS]
        gathered = tl.sum(tl.where(row_idx[:, None] == s, sorted_vals, 0.0), axis=0)
        # gathered has shape [BLOCK_COLS]
        # Write to out rows s*repeat .. s*repeat+repeat-1
        r = 0
        while r < repeat:
            out_r = s * repeat + r
            tl.store(
                out_ptr + out_r * cols + col_idx,
                gathered,
                mask=col_mask,
            )
            r += 1
        s += 1


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((rows * repeat, cols), dtype=x.dtype, device=x.device)

        BLOCK_COLS = 64
        grid = (triton.cdiv(cols, BLOCK_COLS),)
        _sort_repeat_interleave_kernel[grid](
            x,
            out,
            rows,
            cols,
            repeat,
            BLOCK_ROWS=rows,
            BLOCK_COLS=BLOCK_COLS,
        )
        return out
