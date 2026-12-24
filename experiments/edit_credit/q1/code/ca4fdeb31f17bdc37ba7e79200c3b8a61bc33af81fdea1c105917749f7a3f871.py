import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr,
    out_ptr,
    total,
    B, H, W,
    pad_height_1, pad_height_2, pad_width_1, pad_width_2,
    deg2rad_scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    OW = W + pad_width_1 + pad_width_2
    OH = H + pad_height_1 + pad_height_2
    C = 1

    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    b = tmp // OH

    src_x = ow - pad_width_1
    src_y = oh - pad_height_1

    mask_in = (src_x >= 0) & (src_x < W) & (src_y >= 0) & (src_y < H) & mask

    x_off = (b * H + src_y) * W + src_x
    val = tl.load(x_ptr + x_off, mask=mask_in, other=0.0)
    val = val * deg2rad_scale

    tl.store(out_ptr + offs, val, mask=mask)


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

        deg2rad_scale = (3.141592653589793 / 180.0) * radian_scaling

        OH = H + pad_height_1 + pad_height_2
        OW = W + pad_width_1 + pad_width_2
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        total = B * C * OH * OW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_deg2rad_kernel[grid](
            x, out,
            total,
            B, H, W,
            pad_height_1, pad_height_2, pad_width_1, pad_width_2,
            deg2rad_scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
