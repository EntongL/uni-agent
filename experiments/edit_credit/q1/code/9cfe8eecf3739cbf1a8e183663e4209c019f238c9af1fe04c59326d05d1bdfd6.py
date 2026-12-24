import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    R,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # Each program handles one column
    # Sort the column, then write R copies of each sorted element to output
    col = tl.program_id(0)
    if col >= N:
        return

    row_offs = tl.arange(0, BLOCK_M)
    row_mask = row_offs < M

    # Load one column: (BLOCK_M,)
    x_col = tl.load(x_ptr + row_offs * N + col, mask=row_mask, other=float('inf'))

    # Sort ascending: (BLOCK_M,)
    x_sorted = tl.sort(x_col)

    # Write R copies of each sorted element
    # out[i*R + k, col] = x_sorted[i] for i in [0, M), k in [0, R)
    k_offs = tl.arange(0, BLOCK_R)
    for i in range(0, M):
        val = tl.sum(tl.where(row_offs == i, x_sorted, 0.0))
        out_rows = i * R + k_offs
        tl.store(out_ptr + out_rows * N + col, tl.full((BLOCK_R,), val, dtype=x_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), device=x.device, dtype=x.dtype)

        grid = (N,)
        _sort_repeat_interleave_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=M, BLOCK_R=R,
        )
        return out
