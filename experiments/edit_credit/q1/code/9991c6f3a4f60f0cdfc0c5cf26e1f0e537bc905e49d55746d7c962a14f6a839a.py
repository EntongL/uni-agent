import torch
import triton
import triton.language as tl


@triton.jit
def _sort_column_kernel(
    x_ptr, scratch_ptr,
    BLOCK: tl.constexpr,
):
    # One program per column j. N == BLOCK.
    # Sort column j of x (shape BLOCK x BLOCK) ascending in place into scratch.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    col = tl.load(x_ptr + rows * BLOCK + j)
    for i in tl.range(0, BLOCK):
        m = tl.min(col)
        tl.store(scratch_ptr + i * BLOCK + j, m)
        col = tl.where(col == m, float('inf'), col)


@triton.jit
def _repeat_kernel(
    scratch_ptr, out_ptr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    # One program per column j. scratch is the sorted column (BLOCK x BLOCK).
    # torch.repeat_interleave(sorted, R, dim=0): output row (i*R + r) == sorted row i.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    sorted_col = tl.load(scratch_ptr + rows * BLOCK + j)
    r = tl.arange(0, R)
    for i in tl.range(0, BLOCK):
        v = tl.sum(tl.where(rows == i, sorted_col, 0.0))
        tl.store(out_ptr + (i * R + r) * BLOCK + j, v)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.shape[1]
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, M), dtype=x.dtype, device=x.device)
        scratch = torch.empty((N, M), dtype=x.dtype, device=x.device)
        grid = (M,)
        _sort_column_kernel[grid](x, scratch, BLOCK=N, num_warps=4)
        _repeat_kernel[grid](scratch, out, BLOCK=N, R=R, num_warps=4)
        return out
