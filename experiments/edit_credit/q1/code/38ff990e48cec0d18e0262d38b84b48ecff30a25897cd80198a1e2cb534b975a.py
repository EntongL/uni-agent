import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr,
    M: tl.constexpr, N, R: tl.constexpr,
):
    j = tl.program_id(0)
    offs_m = tl.arange(0, M)
    col = tl.load(x_ptr + offs_m * N + j)
    sorted_col = tl.sort(col)
    for i in tl.range(0, M):
        val = tl.sum(tl.where(offs_m == i, sorted_col, 0.0))
        for k in tl.range(0, R):
            tl.store(out_ptr + (i * R + k) * N + j, val)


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
        _sort_repeat_interleave_kernel[grid](
            x, out, M, N, R,
        )
        return out
