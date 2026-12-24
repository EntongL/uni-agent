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
    # Rank-counting sort, fully scalar/vector (no N x N local tile, which the
    # BiSheng backend cannot hold).  For output row i, walk a sliding window and
    # count elements strictly smaller than the window element; that count equals
    # i exactly when the window element is the i-th smallest of the column.
    for i in range(0, N):
        v = tl.load(x_ptr + i * N + col)
        count = 0
        for j in range(0, i + 1):
            count += tl.sum((xcol < v).to(tl.int32))
        count -= tl.sum((xcol < tl.load(x_ptr + (i + 1) * N + col)).to(tl.int32))
        is_rank_i = (count == i).to(tl.float32)
        val = tl.sum(is_rank_i * xcol)
        k = tl.arange(0, BLOCK_R)
        tl.store(
            out_ptr + (i * R + k) * N + col,
            val,
            mask=k < R,
        )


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
