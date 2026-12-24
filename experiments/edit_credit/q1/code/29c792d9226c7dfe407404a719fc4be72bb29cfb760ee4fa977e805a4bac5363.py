import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr,
    out_ptr,
    B, H, W,
    pad_height_1, pad_height_2, pad_width_1, pad_width_2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    o = tl.program_id(0)

    OW = W + pad_width_1 + pad_width_2
    OH = H + pad_height_1 + pad_height_2
    C = 1

    ow = o % OW
    tmp = o // OW
    oh = tmp % OH
    b = tmp // OH

    src_x = ow - pad_width_1
    src_y = oh - pad_height_1

    mask_in = (src_x >= 0) & (src_x < W) & (src_y >= 0) & (src_y < H)

    x_off = ((b * H + src_y) * W + src_x)
    val = tl.load(x_ptr + x_off, mask=mask_in, other=0.0)
    val = val * (math.pi / 180.0) * radian_scaling

    tl.store(out_ptr + o, val)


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
        pad_width_1 = self.pad_width_1
        pad_height_1 = self.pad_height_1
        pad_width_2 = self.pad_width_2
        pad_height_2 = self.pad_height_2
        radian_scaling = self.radian_scaling

        OH = H + pad_height_1 + pad_height_2
        OW = W + pad_width_1 + pad_width_2
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        total = B * C * OH * OW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_deg2rad_kernel[grid](
            x, out,
            B, H, W,
            pad_height_1, pad_height_2, pad_width_1, pad_width_2,
            radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
