import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, M, N, R, BLOCK_M: tl.constexpr):
    # x: (M, N) float; sort ascending along dim=0 then repeat_interleave by R along dim=0
    # out: (M*R, N). One program per output column; BLOCK_M is a power of two >= M.
    c = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    col_mask = c < N
    row_mask = rows < M
    x = tl.load(x_ptr + rows * N + c, mask=row_mask & col_mask, other=float('inf'))
    s = tl.sort(x, 0)  # ascending along the M axis
    for r in range(0, M):
        val = tl.sum(tl.where(rows == r, s, 0.0))
        for k in tl.range(0, R):
            out_row = r * R + k
            tl.store(out_ptr + out_row * N + c, val, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        grid = (N,)
        _sort_repeat_kernel[grid](x, out, M, N, R, BLOCK_M=BLOCK_M)
        return out
