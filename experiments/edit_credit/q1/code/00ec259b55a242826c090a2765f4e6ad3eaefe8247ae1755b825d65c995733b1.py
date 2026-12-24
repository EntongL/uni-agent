import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N, R,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (M, N). Sort along dim 0 (rows), then repeat_interleave along dim 0 by R.
    # Output is (M*R, N).
    #
    # One program handles BLOCK_N columns. For each column, load all M values,
    # sort them, and write R copies.
    #
    # tl.sort only supports the last dim, so we load as (BLOCK_N, BLOCK_M)
    # i.e. transpose: rows become the last axis.
    col = tl.program_id(0)
    j = col * BLOCK_N + tl.arange(0, BLOCK_N)
    j_mask = j < N
    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < M

    # Load transposed: (BLOCK_N, BLOCK_M)
    # x_t[j, i] = x[i, j]
    x_tile = tl.load(x_ptr + rows[None, :] * N + j[:, None],
                     mask=row_mask[None, :] & j_mask[:, None],
                     other=float('inf'))
    # x_tile shape: (BLOCK_N, BLOCK_M)

    # Sort along last dim (BLOCK_M axis) for each column
    sorted_tile = tl.sort(x_tile, dim=1)
    # sorted_tile shape: (BLOCK_N, BLOCK_M), sorted ascending along BLOCK_M

    # Write: for each sorted position i (0..M-1) and repeat r (0..R-1),
    # output row = i * R + r, column j gets sorted_tile[j, i]
    for i in range(0, M):
        val = tl.sum(tl.where(rows[None, :] == i, sorted_tile, 0.0), axis=1)
        # val shape: (BLOCK_N,)
        for r in range(0, R):
            out_row = i * R + r
            tl.store(out_ptr + out_row * N + j, val, mask=j_mask)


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
        _sort_and_repeat_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=M, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
