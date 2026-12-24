import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _constpad1d_cos_kernel(
    X,
    Y,
    width,
    M,
    N,
    pad_l,
    pad_r,
    pad_val,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_SIZE

    col_off = col_start + tl.arange(0, BLOCK_SIZE)
    in_col = col_off - pad_l
    valid = (in_col >= 0) & (in_col < width)

    x_val = tl.load(X + row * width + in_col, mask=valid, other=pad_val)
    out_val = tl.cos(x_val)

    tl.store(Y + row * N + col_off, out_val, mask=col_off < N)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_l = int(padding_size[0])
        self.pad_r = int(padding_size[1])
        self.pad_val = float(padding_value)

    def forward(self, x):
        B, width = x.shape
        pad_l = self.pad_l
        pad_r = self.pad_r
        N = width + pad_l + pad_r

        x = x.contiguous()
        y = torch.empty((B, N), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        num_col_blocks = triton.cdiv(N, BLOCK_SIZE)
        _constpad1d_cos_kernel[(B, num_col_blocks)](
            x, y,
            width, B, N,
            pad_l, pad_r, self.pad_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
