import torch
import triton
import triton.language as tl


@triton.jit
def _sort_column_kernel(
    x_ptr, sorted_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
):
    # grid: (N,)
    # Each program sorts one column of x along dim=0
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    vals = tl.load(x_ptr + rows * N + col, mask=mask, other=float('inf'))

    # selection sort
    for i in tl.range(0, M - 1):
        remaining = tl.where(rows >= i, vals, float('inf'))
        min_val = tl.min(remaining)
        is_min = (rows >= i) & (vals == min_val)
        min_idx = tl.min(tl.where(is_min, rows, M))
        val_i = tl.sum(tl.where(rows == i, vals, 0.0))
        val_min = tl.sum(tl.where(rows == min_idx, vals, 0.0))
        vals = tl.where(rows == i, val_min, vals)
        vals = tl.where(rows == min_idx, val_i, vals)

    tl.store(sorted_ptr + rows * N + col, vals, mask=mask)


@triton.jit
def _repeat_interleave_kernel(
    sorted_ptr, out_ptr,
    M, N, R,
    BLOCK_N: tl.constexpr,
):
    # grid: (M, N // BLOCK_N)
    row = tl.program_id(0)
    n_off = tl.program_id(1)
    cols = tl.arange(0, BLOCK_N)
    col = n_off * BLOCK_N
    val = tl.load(sorted_ptr + row * N + (col + cols))
    for r in tl.range(0, R):
        tl.store(out_ptr + (row * R + r) * N + (col + cols), val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        sorted_x = torch.empty((M, N), dtype=x.dtype, device=x.device)
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        _sort_column_kernel[(N,)](
            x, sorted_x, M, N, BLOCK_M=BLOCK_M,
        )

        BLOCK_N = 128
        n_cols = N // BLOCK_N
        grid = (M, n_cols)
        _repeat_interleave_kernel[grid](
            sorted_x, out, M, N, R, BLOCK_N=BLOCK_N,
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
