import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_col_kernel(x_ptr, out_ptr, N, C, R):
    col = tl.program_id(0)
    rows = tl.arange(0, N)
    x = tl.load(x_ptr + rows * C + col)

    # Sort x in ascending order using iterative min extraction
    # N is 64, so 64 iterations
    x_work = x
    used = tl.zeros((N,), dtype=tl.int32)
    for r in range(N):
        masked = tl.where(used == 0, x_work, float('inf'))
        col_min = tl.min(masked)
        # Write R copies of col_min to output rows r*R .. r*R+R-1
        for k in range(R):
            tl.store(out_ptr + (r * R + k) * C + col, col_min)
        # Mark first occurrence of min as used
        is_min = (x_work == col_min) & (used == 0)
        first_row = tl.min(tl.where(is_min, rows, N))
        used = tl.where(rows == first_row, 1, used)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        N, C = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)

        grid = (C,)
        _sort_repeat_col_kernel[grid](
            x, out, N, C, R,
            num_warps=1,
        )
        return out
