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
    # Use a 2D approach: create output row indices for all M*R rows
    # out_row = i * R + k where i = out_row // R
    # For each output row, source value is x_sorted[out_row // R]
    out_row_offs = tl.arange(0, BLOCK_M * R)
    out_row_mask = out_row_offs < M * R
    src_idx = out_row_offs // R
    # Gather from x_sorted using src_idx
    # We need to index x_sorted by src_idx - use a where-based gather
    # Since BLOCK_M is small (64), we can do this with a reduction
    # Actually, let's just loop over R groups
    for i in range(0, M):
        val = tl.sum(tl.where(row_offs == i, x_sorted, 0.0))
        # Write R consecutive output rows
        k_offs = tl.arange(0, R)
        out_rows = i * R + k_offs
        tl.store(out_ptr + out_rows * N + col, tl.full((R,), val, dtype=x_ptr.dtype.element_ty))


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
            BLOCK_M=M,
        )
        return out
