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
    rows = tl.arange(0, BLOCK_ROWS)
    mask = rows < N
    x = tl.load(x_ptr + rows * N + col, mask=mask, other=0.0)
    s = tl.sort(x)
    for i0 in range(0, N, BLOCK_N):
        i = i0 + tl.arange(0, BLOCK_N)
        imask = i < N
        sel = (rows[None, :] == i[:, None])
        s_i = tl.sum(tl.where(sel, s[None, :], 0.0), axis=1)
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
        BLOCK_ROWS = triton.next_power_of_2(N)
        BLOCK_N = 32
        BLOCK_R = triton.next_power_of_2(R)
        grid = (C,)
        _sort_repeat_interleave_kernel[grid](
            x, out, N, R, BLOCK_N=BLOCK_N, BLOCK_ROWS=BLOCK_ROWS, BLOCK_R=BLOCK_R
        )
        return out
