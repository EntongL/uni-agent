import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    N,
    R,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    h = tl.arange(0, 32)
    # Gather the two 32-element halves of the column via masked gathers
    # (no reshape/slice, no loops).
    x_lo = tl.load(x_ptr + h * N + col, mask=h < N, other=0.0)
    x_hi = tl.load(x_ptr + (h + 32) * N + col, mask=(h + 32) < N, other=0.0)
    # rank[i] = number of elements strictly smaller than xcol[i], computed as
    # the sum of four 32 x 32 quadrant comparisons (small local buffers).
    rank = 0
    rank += tl.sum((x_lo[:, None] < x_lo[None, :]).to(tl.int32), axis=1)
    rank += tl.sum((x_lo[:, None] < x_hi[None, :]).to(tl.int32), axis=1)
    rank += tl.sum((x_hi[:, None] < x_lo[None, :]).to(tl.int32), axis=1)
    rank += tl.sum((x_hi[:, None] < x_hi[None, :]).to(tl.int32), axis=1)
    lo = tl.arange(0, 32)
    hi = lo + 32
    v_lo = tl.load(x_ptr + tl.where(rank == lo, rank, 0) * N + col, mask=lo < N, other=0.0)
    v_hi = tl.load(x_ptr + tl.where(rank == hi, rank, 0) * N + col, mask=hi < N, other=0.0)
    val = tl.where(rows < 32, v_lo, v_hi)
    k = tl.arange(0, BLOCK_R)
    out_row = rows[:, None] * R + k[None, :]
    omask = (rows < N)[:, None] & (k < R)[None, :]
    tl.store(out_ptr + out_row * N + col, val[:, None], mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, C), device=x.device, dtype=x.dtype)
        if x.device.type != 'cpu':
            BLOCK_N = triton.next_power_of_2(N)
            BLOCK_R = triton.next_power_of_2(R)
            grid = (C,)
            _sort_repeat_interleave_kernel[grid](
                x, out, N, R,
                BLOCK_N=BLOCK_N, BLOCK_R=BLOCK_R,
            )
        return out
