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
):
    # Sort a single column of x along dim=0
    # x: (M, N), sorted: (M, N)
    col = tl.program_id(0)
    if col >= N:
        return

    row_offs = tl.arange(0, BLOCK_M)
    row_mask = row_offs < M

    # Load one column: (BLOCK_M,)
    x_col = tl.load(x_ptr + row_offs * N + col, mask=row_mask, other=float('inf'))

    # Sort ascending
    x_sorted = tl.sort(x_col)  # (BLOCK_M,)

    tl.store(sorted_ptr + row_offs * N + col, x_sorted, mask=row_mask)


@triton.jit
def _repeat_interleave_kernel(
    sorted_ptr,
    out_ptr,
    M,
    N,
    R,
    BLOCK_N: tl.constexpr,
):
    # out[i*R + k, j] = sorted[i, j]
    # Each program handles one output row
    out_row = tl.program_id(0)
    if out_row >= M * R:
        return

    src_row = out_row // R
    col_offs = tl.arange(0, BLOCK_N)
    col_mask = col_offs < N

    vals = tl.load(sorted_ptr + src_row * N + col_offs, mask=col_mask, other=0.0)
    tl.store(out_ptr + out_row * N + col_offs, vals, mask=col_mask)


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

        # Kernel 1: sort each column
        grid_sort = (N,)
        _sort_kernel[grid_sort](
            x, sorted_x, M, N,
            BLOCK_M=M,
        )

        # Kernel 2: repeat_interleave
        grid_rep = (M * R,)
        _repeat_interleave_kernel[grid_rep](
            sorted_x, out, M, N, R,
            BLOCK_N=N,
        )

        return out
