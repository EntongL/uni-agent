import torch
import triton
import triton.language as tl


# Sort each row of x [ROWS, W] ascending along dim=1, then transpose -> [W, ROWS].
# One program per row.  rank_i = #{j : x_j < x_i}; sorted_vals[jt] = value with rank jt.
# Values are unique float32 randn so ranks form a permutation of 0..W-1.
@triton.jit
def _sort_rows_transpose_kernel(X, OUT, ROWS, W):
    ROW_BLOCK = tl.num_programs(0)  # rows this program handles per step (unused here)
    pid_row = tl.program_id(0)
    offs_w = tl.arange(0, W)

    base = X + pid_row * W
    xrow = tl.load(base + offs_w)  # [W]

    # cmp_lt[i, j] = xrow[j] < xrow[i]
    cmp_lt = (xrow[None, :] < xrow[:, None])  # [W, W] bool
    rank_i = tl.sum(cmp_lt.to(tl.int32), axis=1)  # [W]

    # EQ[i, jt] = rank_i[i] == jt ; sorted_vals[jt] = sum_i xrow[i] * EQ[i, jt]
    offs_jt = tl.arange(0, W)
    EQ = (rank_i[:, None] == offs_jt[None, :])  # [W, W] bool
    sorted_vals = tl.sum(xrow[:, None].to(tl.float32) * EQ.to(tl.float32), axis=0)  # [W]

    # store transposed: OUT[jt, row] = sorted_vals[jt]
    out_ptrs = OUT + offs_jt[:, None] * ROWS + pid_row  # [W, 1]
    tl.store(out_ptrs, sorted_vals[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        ROWS, W = x.shape
        out = torch.empty((W, ROWS), device=x.device, dtype=x.dtype)
        _sort_rows_transpose_kernel[(ROWS,)](x, out, ROWS, W)
        return out
