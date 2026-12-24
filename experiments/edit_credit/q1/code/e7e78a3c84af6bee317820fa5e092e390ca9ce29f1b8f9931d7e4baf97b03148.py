import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Load the full row to compute amax along dim=1.
    x_row = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))
    row_max = tl.max(x_row, axis=0)

    # Rolled column: out[row, (col-2) mod N].  For col < 2 this wraps to N-2, N-1.
    src = cols - 2
    src = tl.where(src < 0, src + N, src)
    rolled = tl.load(x_ptr + row * N + src, mask=mask, other=0.0)

    # out col 0 holds the row max, out col j+1 holds rolled[j].
    out_row = tl.zeros([BLOCK_N], dtype=x_row.dtype)
    out_row = tl.where(cols == 0, row_max, out_row)
    out_row = tl.where(cols >= 1, rolled, out_row)

    out_cols = tl.arange(0, BLOCK_N)
    out_mask = out_cols < N + 1
    tl.store(out_ptr + row * (N + 1) + out_cols, out_row, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N + 1), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N + 1)
        _amax_roll_cat_kernel[(M,)](
            x,
            out,
            M,
            N,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
