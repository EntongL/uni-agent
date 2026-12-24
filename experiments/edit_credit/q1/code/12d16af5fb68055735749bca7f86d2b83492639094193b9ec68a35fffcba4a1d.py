import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, y_ptr,
    N, C, H, W, OH, OW,
    plw, prw, plh, prh,
    scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    total = N * C * OH * OW
    mask = offs < total

    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # reflect index for width
    iw = ow - plw
    if plw == 1:
        iw = tl.where(iw < 0, -iw, iw)
        iw = tl.where(iw >= W, 2 * W - 2 - iw, iw)
    elif plw == 2:
        iw = tl.where(iw < 0, -iw, iw)
        iw = tl.where(iw >= W, 2 * W - 2 - iw, iw)
        iw = tl.where(iw < 0, -iw, iw)
        iw = tl.where(iw >= W, 2 * W - 2 - iw, iw)
    iw = tl.minimum(iw, W - 1)

    # reflect index for height
    ih = oh - plh
    if plh == 1:
        ih = tl.where(ih < 0, -ih, ih)
        ih = tl.where(ih >= H, 2 * H - 2 - ih, ih)
    elif plh == 2:
        ih = tl.where(ih < 0, -ih, ih)
        ih = tl.where(ih >= H, 2 * H - 2 - ih, ih)
        ih = tl.where(ih < 0, -ih, ih)
        ih = tl.where(ih >= H, 2 * H - 2 - ih, ih)
    ih = tl.minimum(ih, H - 1)

    in_idx = ((n * C + c) * H + ih) * W + iw
    val = tl.load(x_ptr + in_idx, mask=mask)
    out = (val * (math.pi / 180.0)) * scale
    tl.store(y_ptr + offs, out, mask=mask)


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
        OH = H + self.pad_height_1 + self.pad_height_2
        OW = W + self.pad_width_1 + self.pad_width_2
        x = x.contiguous()
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        total = N * C * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, y,
            N, C, H, W, OH, OW,
            self.pad_width_1, self.pad_width_2, self.pad_height_1, self.pad_height_2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
