import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, M, N, R, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x: (M, N) float; sort along dim=0 (ascending) then repeat_interleave by R along dim=0
    # out: (M*R, N)
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N
    cols = n0 + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    # load column of length M
    rows = tl.arange(0, BLOCK_M)
    x = tl.load(x_ptr + rows * N + cols, mask=(rows < M) & col_mask[None, :], other=0.0)
    # sort ascending along the M axis (axis=0)
    s = tl.sort(x, axis=0)
    # s: (BLOCK_M, BLOCK_N); valid rows < M contain sorted values
    # write repeat_interleave: out row = r * R + k gets sorted value r
    # for each sorted row r in [0, M), write to R output rows
    for r in range(0, M):
        val = tl.sum(tl.where(tl.arange(0, BLOCK_M) == r, s, 0.0), axis=0)
        for k in tl.range(0, R):
            out_row = r * R + k
            tl.store(out_ptr + out_row * N + cols, val, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 128
        BLOCK_M = triton.next_power_of_2(M)
        grid = (triton.cdiv(N, BLOCK_N),)
        _sort_repeat_kernel[grid](x, out, M, N, R, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
