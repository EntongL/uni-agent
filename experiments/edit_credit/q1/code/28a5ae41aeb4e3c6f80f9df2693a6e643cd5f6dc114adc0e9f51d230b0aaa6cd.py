import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, scratch_ptr, out_ptr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    # One program per output column j. N == BLOCK.
    # scratch is (BLOCK, M) used to persist the column across loop iterations
    # so the loop-carried dependency is kept in global memory (backend-safe).
    # torch.sort(x, dim=0) sorts each column ascending.
    # torch.repeat_interleave(sorted, R, dim=0): output row (i*R + r) == sorted row i.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)

    for i in tl.range(0, BLOCK):
        col = tl.load(scratch_ptr + rows * BLOCK + j)
        v = tl.min(col)
        r = tl.arange(0, R)
        tl.store(out_ptr + (i * R + r) * BLOCK + j, v)
        col = tl.where(col == v, float('inf'), col)
        tl.store(scratch_ptr + rows * BLOCK + j, col)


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
        scratch = x.clone()
        grid = (M,)
        _sort_and_repeat_kernel[grid](
            x, scratch, out, BLOCK=N, R=R,
            num_warps=4,
        )
        return out
