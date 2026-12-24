import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    M, N, R,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # grid: (N // BLOCK_N,)
    # Each program handles one column-block: sorts all M rows for BLOCK_N columns,
    # then writes the repeated-interleave output.
    n_off = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    col = n_off * BLOCK_N

    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    col_vals = tl.load(x_ptr + rows[:, None] * N + (col + cols)[None, :],
                       mask=mask[:, None], other=float('inf'))

    # selection sort along axis 0 (rows), per column
    for i in tl.range(0, M - 1):
        # find min value per column among rows >= i
        remaining = tl.where(rows[:, None] >= i, col_vals, float('inf'))
        min_val = tl.min(remaining, axis=0)  # shape (BLOCK_N,)
        # find index of first min per column
        is_min = (rows[:, None] >= i) & (col_vals == min_val[None, :])
        min_idx = tl.min(tl.where(is_min, rows[:, None], M), axis=0)  # shape (BLOCK_N,)
        # extract values at i and min_idx
        val_i = tl.sum(tl.where(rows[:, None] == i, col_vals, 0.0), axis=0)
        val_min = tl.sum(tl.where(rows[:, None] == min_idx[None, :], col_vals, 0.0), axis=0)
        # swap
        col_vals = tl.where(rows[:, None] == i, val_min[None, :], col_vals)
        col_vals = tl.where(rows[:, None] == min_idx[None, :], val_i[None, :], col_vals)

    # Now col_vals is sorted along axis 0.
    # repeat_interleave along dim=0: out[row*R + r, col] = col_vals[row, col]
    # Write all M*R rows
    out_rows = tl.arange(0, BLOCK_M * 32)
    for r in tl.range(0, R):
        tl.store(out_ptr + (rows * R + r)[:, None] * N + (col + cols)[None, :],
                 col_vals, mask=mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 128
        n_cols = N // BLOCK_N
        grid = (n_cols,)
        _sort_and_repeat_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out


class Model(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x, _ = torch.sort(x, dim=0)
        x = torch.repeat_interleave(x, self.repeat_interleave_dimensions, dim=0)
        return x
