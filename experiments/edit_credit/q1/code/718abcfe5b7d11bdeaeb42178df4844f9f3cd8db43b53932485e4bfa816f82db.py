import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr,
    out_ptr,
    N,
    M,
    R,
):
    col = tl.program_id(0)
    if col >= N:
        return

    # Load the column: M elements
    row_idx = tl.arange(0, M)
    col_vals = tl.load(x_ptr + row_idx * N + col)

    # Sort ascending (stable).
    sorted_vals = tl.sort(col_vals)

    # repeat_interleave: output row i gets sorted_vals[i // R].
    # So rows [k*R, (k+1)*R) all get sorted_vals[k].
    # We iterate over each source row k and write R consecutive output rows.
    for k in range(M):
        # Extract sorted_vals[k] — use a mask to select
        mask = (row_idx == k)
        val = tl.sum(tl.where(mask, sorted_vals, 0))
        out_rows = k * R + tl.arange(0, R)
        tl.store(out_ptr + out_rows * N + col, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        _sort_and_repeat_kernel[(N,)](x, out, N=N, M=M, R=R)
        return out
