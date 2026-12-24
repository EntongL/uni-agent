import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(
    x_ptr,
    out_ptr,
    M,  # number of rows in input (64)
    N,  # number of columns (128)
    R,  # repeat_interleave factor (32)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles a tile of columns [col_start, col_start+BLOCK_N)
    col_start = tl.program_id(0) * BLOCK_N
    col_offs = col_start + tl.arange(0, BLOCK_N)
    col_mask = col_offs < N

    row_offs = tl.arange(0, BLOCK_M)
    row_mask = row_offs < M
    mask = row_mask[:, None] & col_mask[None, :]

    # Load: (BLOCK_M, BLOCK_N)
    x = tl.load(x_ptr + row_offs[:, None] * N + col_offs[None, :], mask=mask, other=float('inf'))

    # Sort along dim=0 for each column: transpose, sort last axis, transpose back
    x_t = tl.trans(x)  # (BLOCK_N, BLOCK_M)
    x_sorted = tl.sort(x_t)  # (BLOCK_N, BLOCK_M) sorted ascending
    x_sorted = tl.trans(x_sorted)  # (BLOCK_M, BLOCK_N)

    # Write output: for sorted row i, output rows i*R .. i*R+R-1 all get x_sorted[i, :]
    # Output shape: (M * R, N)
    for i in range(0, M):
        # Extract row i from x_sorted: shape (BLOCK_N,)
        vals = tl.sum(tl.where(row_offs[:, None] == i, x_sorted, 0.0), axis=0)
        for k in tl.range(0, R):
            out_row = i * R + k
            tl.store(
                out_ptr + out_row * N + col_offs,
                vals,
                mask=col_mask,
            )


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), device=x.device, dtype=x.dtype)

        BLOCK_N = 128
        BLOCK_M = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _sort_repeat_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
