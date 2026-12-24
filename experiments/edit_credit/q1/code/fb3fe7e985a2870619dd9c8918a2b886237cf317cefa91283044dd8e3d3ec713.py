import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr,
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

    # Now write repeat_interleave: output row r gets sorted_data[r // repeat]
    out_rows = rows * repeat
    # We need to write out_rows values. Loop in chunks.
    # Since we can't index into a register tensor with arbitrary indices,
    # we store sorted_data to out_ptr temporarily, then read from it.
    # Actually, let's just store sorted_data to out_ptr first (rows entries),
    # then use a loop to fill in the repeated values.
    #
    # Alternative: for each output row block, compute src = orow // repeat,
    # and gather from sorted_data. But tl doesn't support gather from registers.
    #
    # Simplest: store sorted_data to out_ptr[0:rows, col], then for each
    # repeat block, copy from the sorted region.
    #
    # Actually the cleanest approach: store sorted to out_ptr, then for
    # each of the `repeat` copies, write the sorted column to the right offset.
    # out[0:rows, col] = sorted
    # out[rows:2*rows, col] = sorted
    # ...
    # out[(repeat-1)*rows : repeat*rows, col] = sorted
    for i in range(repeat):
        dst = out_ptr + (i * rows + row_off) * cols + col
        tl.store(dst, sorted_data, mask=row_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        rows, cols = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((rows * repeat, cols), dtype=x.dtype, device=x.device)

        BLOCK_R = 64
        grid = (cols,)
        _sort_repeat_interleave_kernel[grid](
            x, out, rows, cols, repeat,
            BLOCK_R=BLOCK_R,
        )
        return out
