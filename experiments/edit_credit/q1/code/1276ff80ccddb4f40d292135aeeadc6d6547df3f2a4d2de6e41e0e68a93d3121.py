import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, Y,
    B, H, W, OH, OW,
    hw1, hw2, hh1, hh2,
    deg2rad,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)

    base = pid_b * H * W
    offs = pid_i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < H * W

    ih = offs // W
    iw = offs - ih * W

    # destination coords in padded output plane (single channel)
    dh = ih + hh1
    dw = iw + hw1
    in_mask = mask & (dh < OH) & (dw < OW)

    x = tl.load(X + base + offs, mask=in_mask, other=0.0)
    val = x * deg2rad

    oidx = pid_b * OH * OW + dh * OW + dw
    tl.store(Y + oidx, val, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + self.pad_height_1 + self.pad_height_2
        OW = W + self.pad_width_1 + self.pad_width_2
        out_shape = (B, C, OH, OW)
        y = torch.zeros(out_shape, device=x.device, dtype=x.dtype)

        deg2rad = (math.pi / 180.0) * self.radian_scaling

        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(H * W, BLOCK_SIZE))
        _pad_deg2rad_kernel[grid](
            x, y,
            B, H, W, OH, OW,
            self.pad_width_1, self.pad_width_2,
            self.pad_height_1, self.pad_height_2,
            deg2rad,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
