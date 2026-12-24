import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, out_ptr,
    C, H, W,
    ph1, pw1, ph2, pw2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    pid = tl.program_id(1)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    out_H = H + ph1 + ph2
    out_W = W + pw1 + pw2
    plane = out_H * out_W
    total = C * plane

    base = b * total
    mask = offs < total

    c = offs // plane
    rem = offs % plane
    out_h = rem // out_W
    out_w = rem % out_W

    src_h = out_h - ph1
    src_w = out_w - pw1

    in_mask = (mask & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W))

    # original layout (N, C, H, W): element = b*C*H*W + c*H*W + h*W + w
    in_idx = base + c * (H * W) + src_h * W + src_w
    x = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)

    deg2rad = 0.017453292519943295
    out = x * deg2rad * radian_scaling

    tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H, W = x.shape
        ph1, pw1 = self.pad_height_1, self.pad_width_1
        ph2, pw2 = self.pad_height_2, self.pad_width_2
        out_H = H + ph1 + ph2
        out_W = W + pw1 + pw2

        out = torch.empty((N, C, out_H, out_W), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        total = C * out_H * out_W
        num_blocks = triton.cdiv(total, BLOCK_SIZE)
        grid = (N, num_blocks)
        _pad_deg2rad_kernel[grid](
            x, out,
            C, H, W,
            ph1, pw1, ph2, pw2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
