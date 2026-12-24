import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, tmp_ptr, out_ptr,
    rows, cols, repeat,
    BLOCK_R: tl.constexpr,
):
    col = tl.program_id(0)
    # Load the full column and sort it
    row_off = tl.arange(0, BLOCK_R)
    row_mask = row_off < rows
    ptr = x_ptr + row_off * cols + col
    col_data = tl.load(ptr, mask=row_mask, other=float('inf'))
    sorted_data = tl.sort(col_data)

    # Store sorted data to tmp
    tl.store(tmp_ptr + row_off * cols + col, sorted_data, mask=row_mask)

    # Now build repeat_interleave output:
    # out[r] = tmp[r // repeat] for r in [0, rows*repeat)
    out_rows = rows * repeat
    # Loop over output rows in chunks of BLOCK_R
    out_start = 0
    while out_start < out_rows:
        orow = out_start + tl.arange(0, BLOCK_R)
        orow_mask = orow < out_rows
        src_row = orow // repeat
        src_mask = orow_mask & (src_row < rows)
        val = tl.load(tmp_ptr + src_row * cols + col, mask=src_mask, other=0.0)
        tl.store(out_ptr + orow * cols + col, val, mask=orow_mask)
        out_start += BLOCK_R


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        rows, cols = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((rows * repeat, cols), dtype=x.dtype, device=x.device)
        tmp = torch.empty((rows, cols), dtype=x.dtype, device=x.device)

        BLOCK_R = 64
        grid = (cols,)
        _sort_repeat_interleave_kernel[grid](
            x, tmp, out, rows, cols, repeat,
            BLOCK_R=BLOCK_R,
        )
        return out
