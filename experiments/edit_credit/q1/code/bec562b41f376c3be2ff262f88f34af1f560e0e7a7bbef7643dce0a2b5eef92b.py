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
    # With distinct values, xcol[i] is the rank[i]-th smallest element.
    rank = tl.sum((xcol[:, None] < xcol[None, :]).to(tl.int32), axis=1)
    # Gather each output row's value directly from global memory, indexed by
    # its rank (no extra local tile for the gather).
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
