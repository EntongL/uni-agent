import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_flip_kernel(
    Xp, Yp,
    B, C, H, W,
    OUT_H, OUT_W,
    padding_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid // (OUT_H * OUT_W)
    rem = pid % (OUT_H * OUT_W)
    j = rem // OUT_W
    l = rem % OUT_W

    # flipped source indices
    si = B - 1 - i
    sj = OUT_H - 1 - j
    ss = (OUT_W - 1) - l

    offs = tl.arange(0, BLOCK_SIZE)
    # output column within this (i, j) row
    col = ss + offs

    in_x = (sj >= 2) & (sj < (H + 2)) & (col >= 2) & (col < (W + 2))
    src_col = col - 2
    row_in = sj - 2

    x_base = Xp + (si * C) * (H * W) + row_in * W + src_col
    mask = offs < OUT_W
    val = tl.load(x_base, mask=mask & in_x, other=padding_value)
    val = tl.where(in_x, val, padding_value)

    y_base = Yp + (i * C) * (OUT_H * OUT_W) + j * OUT_W + ss + offs
    tl.store(y_base, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        OUT_H = H + 4
        OUT_W = W + 4
        y = torch.empty((B, C, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        grid = (B * C * OUT_H, 1, 1)
        _pad2d_flip_kernel[grid](
            x, y,
            B, C, H, W,
            OUT_H, OUT_W,
            self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
