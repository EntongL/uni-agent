import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    # One program per output column j. N == BLOCK.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    col = tl.load(x_ptr + rows * BLOCK + j)

    # Selection sort ascending using only reductions (no cross-lane gather).
    for i in tl.range(0, BLOCK):
        m = tl.min(col)
        r = tl.arange(0, R)
        tl.store(out_ptr + (i * R + r) * BLOCK + j, m)
        col = tl.where(col == m, float('inf'), col)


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
            x, out, BLOCK=N, R=R,
            num_warps=4,
        )
        return out
