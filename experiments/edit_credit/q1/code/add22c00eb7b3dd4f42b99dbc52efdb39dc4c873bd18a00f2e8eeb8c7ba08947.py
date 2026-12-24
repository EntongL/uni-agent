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
    col = tl.program_id(0)
    if col >= N:
        return

    row_offs = tl.arange(0, BLOCK_M)
    row_mask = row_offs < M

    x_col = tl.load(x_ptr + row_offs * N + col, mask=row_mask, other=float('inf'))
    x_sorted = tl.sort(x_col)
    tl.store(sorted_ptr + row_offs * N + col, x_sorted, mask=row_mask)


@triton.jit
def _repeat_interleave_kernel(
    sorted_ptr,
    out_ptr,
    M,
    N,
    R,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # out[i*R + k, j] = sorted[i, j]
    # Each program handles BLOCK_R source rows and all N columns
    # For each source row i, write R output rows
    row_start = tl.program_id(0) * BLOCK_R
    col_offs = tl.arange(0, BLOCK_N)
    col_mask = col_offs < N

    for i in range(0, BLOCK_R):
        src_row = row_start + i
        if src_row >= M:
            break
        # Load source row: (BLOCK_N,)
        vals = tl.load(sorted_ptr + src_row * N + col_offs, mask=col_mask, other=0.0)
        # Write R copies
        for k in range(0, R):
            out_row = src_row * R + k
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

        # Kernel 2: repeat_interleave, process 4 source rows per program
        BLOCK_R = 4
        BLOCK_N = N
        grid_rep = (triton.cdiv(M, BLOCK_R),)
        _repeat_interleave_kernel[grid_rep](
            sorted_x, out, M, N, R,
            BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N,
        )

        return out
