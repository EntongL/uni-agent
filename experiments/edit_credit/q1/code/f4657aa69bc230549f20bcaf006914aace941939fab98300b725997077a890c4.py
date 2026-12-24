import torch
import triton
import triton.language as tl


@triton.jit
def _sort_kernel(
    x_ptr,
    sorted_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Sort x along dim=0 for each column
    # x: (M, N), sorted: (M, N)
    col_start = tl.program_id(0) * BLOCK_N
    col_offs = col_start + tl.arange(0, BLOCK_N)
    col_mask = col_offs < N

    row_offs = tl.arange(0, BLOCK_M)
    row_mask = row_offs < M
    mask = row_mask[:, None] & col_mask[None, :]

    x = tl.load(x_ptr + row_offs[:, None] * N + col_offs[None, :], mask=mask, other=float('inf'))

    # Sort along dim=0: transpose, sort last axis, transpose back
    x_t = tl.trans(x)  # (BLOCK_N, BLOCK_M)
    x_sorted = tl.sort(x_t)  # (BLOCK_N, BLOCK_M)
    x_sorted = tl.trans(x_sorted)  # (BLOCK_M, BLOCK_N)

    tl.store(sorted_ptr + row_offs[:, None] * N + col_offs[None, :], x_sorted, mask=mask)


@triton.jit
def _repeat_interleave_kernel(
    sorted_ptr,
    out_ptr,
    M,
    N,
    R,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # out[i*R + k, j] = sorted[i, j] for i in [0, M), k in [0, R)
    # Each program handles a block of output rows
    row_start = tl.program_id(0) * BLOCK_M
    row_offs = row_start + tl.arange(0, BLOCK_M)
    row_mask = row_offs < M * R

    col_offs = tl.arange(0, BLOCK_N)
    col_mask = col_offs < N

    mask = row_mask[:, None] & col_mask[None, :]

    # For each output row, the source row is row // R
    src_rows = row_offs // R
    vals = tl.load(sorted_ptr + src_rows[:, None] * N + col_offs[None, :], mask=mask, other=0.0)

    tl.store(out_ptr + row_offs[:, None] * N + col_offs[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        device = x.device

        sorted_x = torch.empty((M, N), device=device, dtype=x.dtype)
        out = torch.empty((M * R, N), device=device, dtype=x.dtype)

        BLOCK_N = 128
        BLOCK_M = 64

        # Kernel 1: sort
        grid_sort = (triton.cdiv(N, BLOCK_N),)
        _sort_kernel[grid_sort](
            x, sorted_x, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        # Kernel 2: repeat_interleave
        BLOCK_M_OUT = 256
        grid_rep = (triton.cdiv(M * R, BLOCK_M_OUT),)
        _repeat_interleave_kernel[grid_rep](
            sorted_x, out, M, N, R,
            BLOCK_M=BLOCK_M_OUT, BLOCK_N=BLOCK_N,
        )

        return out
