import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    N,           # number of columns
    R,           # repeat_interleave factor
    ROWS,        # number of rows in x
    BLOCK: tl.constexpr,
):
    # One program handles one column (n). Load the whole column, sort it
    # ascending via iterative min-extraction, then write each element
    # repeated R times.
    n = tl.program_id(0)

    rows = tl.arange(0, BLOCK)
    mask = rows < ROWS
    vals = tl.load(x_ptr + rows * N + n, mask=mask, other=float('inf'))

    # Iteratively extract the minimum ROWS times to produce a sorted vector.
    # Each iteration: find current min, place it at position `step`, then
    # remove it by setting that lane to +inf.
    out_vals = tl.zeros([BLOCK], dtype=vals.dtype)
    for step in tl.range(0, ROWS):
        cur_min = tl.min(vals)
        # lanes equal to the min get this value at position `step`
        is_min = vals == cur_min
        out_vals = tl.where(rows == step, cur_min, out_vals)
        # remove one occurrence of the min (the lowest lane)
        # mark the first lane holding the min as removed
        remove = is_min & (rows == tl.min(tl.where(is_min, rows, BLOCK)))
        vals = tl.where(remove, float('inf'), vals)

    # Each sorted value (at position i) is repeated R times consecutively.
    out_rows = tl.arange(0, ROWS) * R
    tl.store(out_ptr + out_rows * N + n, out_vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((rows * R, cols), dtype=x.dtype, device=x.device)
        ROWS = rows
        BLOCK = triton.next_power_of_2(ROWS)
        _sort_repeat_interleave_kernel[(cols,)](
            x, out, cols, R, ROWS, BLOCK=BLOCK,
        )
        return out
