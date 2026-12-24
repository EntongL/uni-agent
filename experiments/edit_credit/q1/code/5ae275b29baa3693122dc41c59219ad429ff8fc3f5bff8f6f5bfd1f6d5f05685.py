import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, M, N, R, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x: (M, N) float; sort ascending along dim=0 then repeat_interleave by R along dim=0
    # out: (M*R, N). BLOCK_M is a power of two >= M; pad rows hold +inf so they sort last.
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N
    cols = n0 + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < M
    x = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=row_mask[:, None] & col_mask[None, :], other=float('inf'))

    # tournament (parallel prefix-min) sort along axis 0, fully unrolled (5 passes for BLOCK_M=64)
    g = tl.reshape(x, (32, 2, BLOCK_N))
    a0 = g[:, 0, :]; b0 = g[:, 1, :]
    x = tl.reshape(tl.join(tl.minimum(a0, b0), tl.maximum(a0, b0)), (BLOCK_M, BLOCK_N))
    g = tl.reshape(x, (16, 2, BLOCK_N))
    a1 = g[:, 0, :]; b1 = g[:, 1, :]
    x = tl.reshape(tl.join(tl.minimum(a1, b1), tl.maximum(a1, b1)), (BLOCK_M, BLOCK_N))
    g = tl.reshape(x, (8, 2, BLOCK_N))
    a2 = g[:, 0, :]; b2 = g[:, 1, :]
    x = tl.reshape(tl.join(tl.minimum(a2, b2), tl.maximum(a2, b2)), (BLOCK_M, BLOCK_N))
    g = tl.reshape(x, (4, 2, BLOCK_N))
    a3 = g[:, 0, :]; b3 = g[:, 1, :]
    x = tl.reshape(tl.join(tl.minimum(a3, b3), tl.maximum(a3, b3)), (BLOCK_M, BLOCK_N))
    g = tl.reshape(x, (2, 2, BLOCK_N))
    a4 = g[:, 0, :]; b4 = g[:, 1, :]
    x = tl.reshape(tl.join(tl.minimum(a4, b4), tl.maximum(a4, b4)), (BLOCK_M, BLOCK_N))

    # rows [0, M) now hold the ascending-sorted column; write repeat_interleave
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
