import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_flip_kernel(
    Xp, Yp,
    B, C, H, W,
    OUT_H, OUT_W,
    BLOCK_SIZE: tl.constexpr,
    padding_value,
):
    # one program per (i, j); pid = i * OUT_H + j  (C == 1)
    pid = tl.program_id(0)
    i = pid // OUT_H
    j = pid - i * OUT_H

    # flipped source batch/height
    si = B - 1 - i
    sj = OUT_H - 1 - j
    row_in = sj - 2
    in_row = (sj >= 2) & (sj < (H + 2))

    offs = tl.arange(0, BLOCK_SIZE)
    col = offs  # output column index l
    # flip col: source padded col = OUT_W - 1 - l ; in-x col = src_col + 2
    in_col = OUT_W - 1 - col + 2
    valid = (in_col >= 0) & (in_col < W)
    src_col = in_col - 2
    in_x = in_row & valid

    x_base = Xp + (si * C) * (H * W) + row_in * W + src_col
    val = tl.load(x_base, mask=in_x, other=padding_value)
    val = tl.where(in_x, val, padding_value)

    y_base = Yp + (i * C) * (OUT_H * OUT_W) + j * OUT_W + col
    tl.store(y_base, val, mask=offs < OUT_W)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        OUT_H = H + 4
        OUT_W = W + 4
        y = torch.empty((B, C, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 512
        grid = (B * C * OUT_H, 1, 1)
        _pad2d_flip_kernel[grid](
            x, y,
            B, C, H, W,
            OUT_H, OUT_W,
            BLOCK_SIZE,
            self.padding_value,
        )
        return y
