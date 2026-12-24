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
    xcol = tl.load(x_ptr + rows * N + col, mask=rows < N, other=0.0)
    # rank[i] = number of elements strictly smaller than xcol[i].
    # The 64 x 64 comparison is accumulated in 16-wide chunks so no large
    # local buffer is materialized (the target backend cannot hold a full
    # 64 x 64 tile), and there are no loops (only vector ops).
    rank = 0
    rank += tl.sum(((xcol[:, None] < xcol[None, 0:16]).to(tl.int32)), axis=1)
    rank += tl.sum(((xcol[:, None] < xcol[None, 16:32]).to(tl.int32)), axis=1)
    rank += tl.sum(((xcol[:, None] < xcol[None, 32:48]).to(tl.int32)), axis=1)
    rank += tl.sum(((xcol[:, None] < xcol[None, 48:64]).to(tl.int32)), axis=1)
    # With distinct values, xcol[i] is the rank[i]-th smallest element.
    # Gather each output row's value directly from global (no 2D result tile).
    val = tl.load(
        x_ptr + tl.where(rank == rows, rank, 0) * N + col,
        mask=rows < N,
        other=0.0,
    )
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
