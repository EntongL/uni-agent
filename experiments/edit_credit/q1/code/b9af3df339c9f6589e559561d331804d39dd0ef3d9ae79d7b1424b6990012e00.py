import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_square_row_kernel(
    x_ptr,
    y_ptr,
    row_len,
    row_stride,
    n_rows,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = x_ptr + pid.to(tl.int64) * row_stride
    ybase = y_ptr + pid.to(tl.int64) * row_stride
    offs = tl.arange(0, BLOCK_SIZE)
    for col0 in range(0, row_len, BLOCK_SIZE):
        c = col0 + offs
        amask = c < row_len
        xb = tl.load(base + c, mask=amask, other=0.0)
        sq = xb * xb
        sig = tl.sigmoid(sq)
        out = sq * sig
        tl.store(ybase + c, out, mask=amask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xin = x.contiguous()
        nd = xin.ndim
        if nd == 0:
            n_rows, row_len, rs = 1, 1, 1
        elif nd == 1:
            n_rows, row_len, rs = 1, xin.shape[0], 1
        else:
            row_len = xin.stride(-1)
            n_rows = xin.numel() // row_len
            rs = xin.stride(-2)

        out = torch.empty_like(xin)
        if row_len >= 32:
            BS = 128
        else:
            BS = 16
        grid = (n_rows,)
        _silu_square_row_kernel[grid](
            xin, out, row_len, rs, n_rows, BLOCK_SIZE=BS
        )
        return out
