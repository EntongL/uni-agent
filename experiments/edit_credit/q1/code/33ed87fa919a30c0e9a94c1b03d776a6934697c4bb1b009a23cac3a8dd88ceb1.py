import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, y_ptr,
    H, W, C, N,
    out_h0, out_w0,
    out_h, out_w,
    deg2rad_const,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    total = out_h * out_w

    valid = offs < total
    offs = tl.where(valid, offs, 0)

    c = offs % W
    hw = offs // W
    r = hw % H
    b = hw // H

    src_r = r - out_h0
    src_c = c - out_w0
    inside = (src_r >= 0) & (src_r < H) & (src_c >= 0) & (src_c < W) & valid

    src_idx = b * C * H * W + (src_r * W + src_c)
    x = tl.load(x_ptr + src_idx, mask=inside, other=0.0)
    val = tl.where(inside, x * deg2rad_const, 0.0)

    tl.store(y_ptr + offs, val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        deg2rad_const = (180.0 / math.pi) * self.radian_scaling
        N, C, H, W = x.shape
        out_h = H + self.pad_height_1 + self.pad_height_2
        out_w = W + self.pad_width_1 + self.pad_width_2
        y = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        total = N * C * out_h * out_w
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, y, H, W, C, N,
            self.pad_height_1, self.pad_width_1,
            out_h, out_w,
            deg2rad_const,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
