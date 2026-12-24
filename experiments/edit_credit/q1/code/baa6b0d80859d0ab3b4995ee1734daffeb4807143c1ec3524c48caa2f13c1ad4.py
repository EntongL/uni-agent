import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    # One program per output column j. N == BLOCK.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    col = tl.load(x_ptr + rows * N + j)

    # Selection sort ascending using only reductions (no cross-lane gather).
    # At step i, find the min of the remaining (mask already-placed to +inf),
    # write it to output row i, and mask it out of col.
    for i in range(0, N):
        m = tl.min(col)
        # store this sorted value into all R repeated output rows
        r = tl.arange(0, R)
        tl.store(out_ptr + (i * R + r) * N + j, m)
        # mask out one occurrence of the min
        col = tl.where(col == m, float('inf'), col)

    # ensure no leftover (col fully consumed)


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
        grid = (M,)
        _sort_and_repeat_kernel[grid](
            x, out, N, BLOCK=N, R=R,
            num_warps=4,
        )
        return out
