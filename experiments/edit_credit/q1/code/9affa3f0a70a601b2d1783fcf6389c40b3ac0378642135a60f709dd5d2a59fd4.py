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
    BLOCK_ROWS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    col = tl.program_id(0)
    # For each output row i, compute s_i = i-th smallest of column col.
    for i0 in range(0, N, BLOCK_N):
        i = i0 + tl.arange(0, BLOCK_N)
        imask = i < N
        # count elements strictly less than x[i]
        lt = tl.zeros((BLOCK_N, BLOCK_ROWS), dtype=tl.int32)
        for r0 in range(0, N, BLOCK_ROWS):
            r = r0 + tl.arange(0, BLOCK_ROWS)
            rm = r < N
            xv = tl.load(x_ptr + r * N + col, mask=rm, other=float('inf'))
            xiv = tl.load(x_ptr + i * N + col, mask=imask, other=0.0)
            lt += (xv[None, :] < xiv[:, None]).to(tl.int32)
        rank = tl.sum(lt, axis=1)
        # s_i = value whose rank == i
        sel = (rank[None, :] == i[:, None])
        s_i = tl.sum(tl.where(sel, xiv[None, :], 0.0), axis=1)
        k = tl.arange(0, BLOCK_R)
        kmask = k < R
        out_row = i[:, None] * R + k[None, :]
        omask = imask[:, None] & kmask[None, :]
        tl.store(out_ptr + out_row * N + col, s_i[:, None], mask=omask)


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
            BLOCK_N = 32
            BLOCK_ROWS = 32
            BLOCK_R = triton.next_power_of_2(R)
            grid = (C,)
            _sort_repeat_interleave_kernel[grid](
                x, out, N, R,
                BLOCK_N=BLOCK_N, BLOCK_ROWS=BLOCK_ROWS, BLOCK_R=BLOCK_R,
            )
        return out
