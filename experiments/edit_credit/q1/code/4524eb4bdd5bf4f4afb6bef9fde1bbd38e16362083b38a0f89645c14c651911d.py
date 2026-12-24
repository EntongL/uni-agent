import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    N,           # number of columns
    R: tl.constexpr,   # repeat_interleave factor
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program handles one column (n). Repeatedly extract the current
    # minimum and store it (repeated R times) into the output. Only `vals`
    # is loop-carried.
    n = tl.program_id(0)

    rows = tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + rows * N + n)

    rep = tl.arange(0, R)  # 0..R-1
    for step in tl.range(0, ROWS):
        cur_min = tl.min(vals)
        # store this sorted value into the R consecutive output rows
        out_idx = (step * R + rep) * N + n
        tl.store(out_ptr + out_idx, tl.full([R], cur_min, dtype=vals.dtype))
        # remove the lowest-index lane holding the min
        is_min = vals == cur_min
        remove = is_min & (rows == tl.min(tl.where(is_min, rows, BLOCK)))
        vals = tl.where(remove, float('inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((rows * R, cols), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(rows)
        _sort_repeat_interleave_kernel[(cols,)](
            x, out, cols, R=R, ROWS=rows, BLOCK=BLOCK,
        )
        return out
