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
    # ascending, then write each element repeated R times.
    n = tl.program_id(0)

    rows = tl.arange(0, ROWS)
    vals = tl.load(x_ptr + rows * N + n)

    # Ascending sort of the column.
    order = tl.argsort(vals)
    sorted_vals = tl.gather(vals, order, 0)

    # Each sorted value is repeated R times consecutively in the output.
    # Output row index for the i-th sorted value is i * R.
    out_rows = tl.arange(0, ROWS) * R
    tl.store(out_ptr + out_rows * N + n, sorted_vals)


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
