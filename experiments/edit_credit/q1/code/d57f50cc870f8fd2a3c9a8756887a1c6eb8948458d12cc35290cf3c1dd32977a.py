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
    # tournament (parallel prefix min) sort along axis 0, ascending
    # after the pass of size s, the first s rows hold the s smallest values
    s = 1
    while s < BLOCK_M:
        # gather = (s//2, s//2, 1, 1); 128x64x1x1 x 4 = 32768 elems, fits in a reduction
        gather = tl.reshape(x, (BLOCK_M // s, s // 2, 2, BLOCK_N))
        a = tl.reshape(gather, (BLOCK_M // s, s // 2, BLOCK_N, 2))
        left = tl.minimum(a[:, :, :, 0], a[:, :, :, 1])
        right = tl.maximum(a[:, :, :, 0], a[:, :, :, 1])
        left_full = tl.reshape(left, (BLOCK_M // s, s // 2, 1, BLOCK_N))
        right_full = tl.reshape(right, (BLOCK_M // s, s // 2, 1, BLOCK_N))
        part = tl.join(left_full, right_full)
        part = tl.reshape(part, (BLOCK_M // s, s, BLOCK_N))
        # prefix min over the s axis, folded into (1, s, BLOCK_N)
        flat = tl.reshape(part, (1, BLOCK_M // s, s, BLOCK_N))
        m = tl.minimum(flat[:, 0, :, :], flat[:, 1, :, :])
        for i in range(2, BLOCK_M // s):
            m = tl.minimum(m, flat[:, i, :, :])
        pref = tl.reshape(m, (1, s, BLOCK_N))
        # first (s//2) of each group = prefix min; second half = right (unchanged)
        part_full = tl.reshape(part, (BLOCK_M // s, s // 2, 2, BLOCK_N))
        out_left = tl.reshape(pref, (BLOCK_M // s, s // 2, 1, BLOCK_N))
        out_right = tl.reshape(part_full[:, :, 1, :], (BLOCK_M // s, s // 2, 1, BLOCK_N))
        new_part = tl.join(out_left, out_right)
        x = tl.reshape(new_part, (BLOCK_M, BLOCK_N))
        s = s * 2
    # x rows [0, M) now hold the ascending-sorted column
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
