import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N, R,
                             BLOCK_M: tl.constexpr):
    # x is (M, N). Sort along dim 0 (rows), then repeat_interleave along dim 0 by R.
    # Output is (M*R, N).
    # One program per column. Load M values, sort, write R copies each.
    j = tl.program_id(0)
    if j >= N:
        return
    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < M
    # Load column j: (BLOCK_M,)
    x_col = tl.load(x_ptr + rows * N + j, mask=row_mask, other=float('inf'))
    # Sort 1D vector
    x_sorted = tl.sort(x_col)
    # Write R copies of each sorted element
    for i in range(0, M):
        val = tl.sum(tl.where(rows == i, x_sorted, 0.0))
        for r in range(0, R):
            out_row = i * R + r
            tl.store(out_ptr + out_row * N + j, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        grid = (N,)
        _sort_and_repeat_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=M,
            num_warps=4,
        )
        return out
