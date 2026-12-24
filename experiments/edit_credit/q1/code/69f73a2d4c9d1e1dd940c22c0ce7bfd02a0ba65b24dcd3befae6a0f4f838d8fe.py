import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, Y,
    W, W2, pwr,
    DEG2RAD, SCALE,
    BW: tl.constexpr,
):
    row_id = tl.program_id(0)   # = n*C*H2 + c*H2 + h2 (row identity, no arithmetic needed)
    pid_nc = tl.program_id(1)   # = n*C + c
    pid_w = tl.program_id(2)

    rw = pid_w * BW + tl.arange(0, BW)
    mask_w = rw < W2

    sw = rw - pwr
    valid = mask_w & (sw >= 0) & (sw < W)

    xoff = pid_nc * W + sw
    xoff = tl.where(valid, xoff, 0)
    val = tl.load(X + xoff, mask=valid, other=0.0)
    out = val * DEG2RAD * SCALE

    yoff = row_id * W2 + rw
    tl.store(Y + yoff, out, mask=mask_w)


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
        pwr = self.pad_width_2
        phr = self.pad_height_2
        phl = self.pad_height_1
        H2 = H + phl + phr
        W2 = W + self.pad_width_1 + pwr

        out = torch.empty((N, C, H2, W2), dtype=x.dtype, device=x.device)

        DEG2RAD = math.pi / 180.0
        SCALE = self.radian_scaling

        BW = 32
        grid = (H2, N * C, triton.cdiv(W2, BW))
        _pad_deg2rad_kernel[grid](
            x, out,
            W, W2, pwr,
            DEG2RAD, SCALE,
            BW=BW,
        )
        return out
