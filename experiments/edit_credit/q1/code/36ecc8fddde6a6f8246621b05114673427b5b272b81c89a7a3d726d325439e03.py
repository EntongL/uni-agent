import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(
    X, Y,
    out_rows, n_cols,
    repeat_times,
    BLOCK_OUT: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    row0 = tl.program_id(0) * BLOCK_OUT
    col0 = tl.program_id(1) * BLOCK_COL

    orow = row0 + tl.arange(0, BLOCK_OUT)
    col = col0 + tl.arange(0, BLOCK_COL)

    orow_mask = orow < out_rows
    col_mask = col < n_cols

    src_row = orow // repeat_times

    mask2d = orow_mask[:, None] & col_mask[None, :]

    xoffs = src_row[:, None] * n_cols + col[None, :]
    yoffs = orow[:, None] * n_cols + col[None, :]
    x = tl.load(X + xoffs, mask=mask2d, other=0.0)
    y = tl.maximum(x, 0.0)
    tl.store(Y + yoffs, y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        n_rows_in, n_cols = x.shape
        rt = self.repeat_times
        out_rows = n_rows_in * rt

        y = torch.empty((out_rows, n_cols), device=x.device, dtype=x.dtype)

        BLOCK_OUT = 32
        BLOCK_COL = max(16, triton.next_power_of_2(n_cols))

        grid = (triton.cdiv(out_rows, BLOCK_OUT), triton.cdiv(n_cols, BLOCK_COL))
        _repeat_interleave_relu_kernel[grid](
            x, y,
            out_rows, n_cols,
            rt,
            BLOCK_OUT=BLOCK_OUT,
            BLOCK_COL=BLOCK_COL,
        )
        return y
