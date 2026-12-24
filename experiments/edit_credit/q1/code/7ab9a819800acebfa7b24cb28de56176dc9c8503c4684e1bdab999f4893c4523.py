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
    # Each program handles one column.
    # Load the column (rows elements), sort, then write each element repeated.
    col = tl.program_id(0)

    row_idx = tl.arange(0, BLOCK_ROWS)
    row_mask = row_idx < rows

    # Load column: shape [BLOCK_ROWS]
    vals = tl.load(x_ptr + row_idx * cols + col, mask=row_mask, other=0.0)

    # Sort along the (only) dimension - tl.sort works on the last dim
    sorted_vals = tl.sort(vals, dim=0)

    # Write: for each source row s, write to out rows s*repeat .. s*repeat+repeat-1
    s = 0
    while s < rows:
        # Gather row s from sorted_vals
        gathered = tl.sum(tl.where(row_idx == s, sorted_vals, 0.0), axis=0)
        r = 0
        while r < repeat:
            out_r = s * repeat + r
            tl.store(out_ptr + out_r * cols + col, gathered)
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

        grid = (cols,)
        _sort_repeat_interleave_kernel[grid](
            x,
            out,
            rows,
            cols,
            repeat,
            BLOCK_ROWS=rows,
            BLOCK_COLS=1,
        )
        return out
