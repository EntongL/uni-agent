import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, M, N, R, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x: (M, N) float; sort ascending along dim=0 then repeat_interleave by R along dim=0
    # out: (M*R, N)
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N
    cols = n0 + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < M
    x = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=float('inf'))
    # insertion sort along axis 0 (the M axis), ascending
    for i in range(1, M):
        cur = tl.sum(tl.where(rows == i, x, 0.0), axis=0)  # (BLOCK_N,)
        for j in range(i - 1, -1, -1):
            v = tl.sum(tl.where(rows == j, x, 0.0), axis=0)  # (BLOCK_N,)
            gt = v > cur
            cur = tl.where(gt, v, cur)
            x = tl.where(rows == j, tl.where(gt, cur, v), x)
    # x now holds the ascending-sorted column in rows [0, M)
    for r in range(0, M):
        val = tl.sum(tl.where(rows == r, x, 0.0), axis=0)  # (BLOCK_N,)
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
