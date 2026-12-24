import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    N,           # number of columns
    R,           # repeat_interleave factor
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program handles one column (n).
    n = tl.program_id(0)

    rows = tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + rows * N + n)

    # Rank of each element: number of elements strictly smaller, plus the
    # number of equal elements at a lower index (stable tie-break).
    # less[j,k] = vals[k] < vals[j]
    # eq_lower[j,k] = vals[k] == vals[j] and k < j
    v_row = vals[:, None]   # [BLOCK, 1]  -> vals[j]
    v_col = vals[None, :]   # [1, BLOCK]  -> vals[k]
    r_row = rows[:, None]
    r_col = rows[None, :]
    less = (v_col < v_row).to(tl.int32)
    eq_lower = ((v_col == v_row) & (r_col < r_row)).to(tl.int32)
    rank = tl.sum(less + eq_lower, axis=1)   # [BLOCK]

    # For each sorted position i (0..ROWS-1), find the element whose rank == i
    # and write its value, repeated R times.
    pos = tl.arange(0, ROWS)
    # match[i, j] = rank[j] == i
    match = (rank[None, :] == pos[:, None]).to(tl.int32)  # [ROWS, BLOCK]
    sorted_vals = tl.sum(match * vals[None, :], axis=1)   # [ROWS]

    out_rows = pos * R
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
        BLOCK = triton.next_power_of_2(rows)
        _sort_repeat_interleave_kernel[(cols,)](
            x, out, cols, R, ROWS=rows, BLOCK=BLOCK,
        )
        return out
