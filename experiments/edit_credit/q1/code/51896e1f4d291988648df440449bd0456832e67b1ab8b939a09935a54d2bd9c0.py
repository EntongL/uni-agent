import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr,
    M, N, R,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one column j. Load the column (M rows), sort
    # ascending, then write R interleaved copies.
    j = tl.program_id(0)
    offs_m = tl.arange(0, M)
    col = tl.load(x_ptr + offs_m * N + j)
    sorted_col = tl.sort(col)  # ascending by default
    # out row index for input row i is: i * R + k for k in [0, R)
    # out has M*R rows. For each i, write R consecutive rows.
    for i in tl.range(0, M):
        val = tl.sum(tl.where(offs_m == i, sorted_col, 0.0))
        for k in tl.range(0, R):
            tl.store(out_ptr + (i * R + k) * N + j, val)


@triton.jit
def _sort_repeat_interleave_kernel_vec(
    x_ptr, out_ptr,
    M, N, R,
    BLOCK_N: tl.constexpr,
):
    # Vectorized: each program handles BLOCK_N columns.
    pid = tl.program_id(0)
    offs_j = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_j = offs_j < N
    offs_m = tl.arange(0, M)
    # load (M, BLOCK_N) tile
    tile = tl.load(x_ptr + offs_m[:, None] * N + offs_j[None, :],
                   mask=mask_j[None, :], other=0.0)
    # sort along axis 0 (rows)
    sorted_tile = tl.sort(tile, axis=0)  # (M, BLOCK_N) ascending along M
    # write: for each input row i, R consecutive output rows
    for i in tl.range(0, M):
        row = tl.sum(tl.where(offs_m[:, None] == i, sorted_tile, 0.0), axis=0)
        for k in tl.range(0, R):
            tl.store(out_ptr + (i * R + k) * N + offs_j, row,
                     mask=mask_j)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _sort_repeat_interleave_kernel_vec[grid](
            x, out, M, N, R, BLOCK_N=BLOCK_N,
        )
        return out
