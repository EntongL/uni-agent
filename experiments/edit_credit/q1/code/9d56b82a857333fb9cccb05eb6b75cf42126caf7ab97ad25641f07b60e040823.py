import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, N, COLS, R, BLOCK_N: tl.constexpr):
    # x is [N, COLS]; sort each column (dim 0) ascending, then
    # repeat_interleave along dim 0 by R. Output shape [N*R, COLS].
    col = tl.program_id(0)
    idx = tl.arange(0, BLOCK_N)
    mask = idx < N
    vals = tl.load(x_ptr + idx * COLS + col, mask=mask, other=float('inf'))
    vals = tl.sort(vals)
    # write R copies of each sorted element
    for r in tl.range(0, R):
        out_row = idx * R + r
        tl.store(out_ptr + out_row * COLS + col, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, COLS = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, COLS), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _sort_repeat_kernel[(COLS,)](x, out, N, COLS, R, BLOCK_N=BLOCK_N)
        return out
