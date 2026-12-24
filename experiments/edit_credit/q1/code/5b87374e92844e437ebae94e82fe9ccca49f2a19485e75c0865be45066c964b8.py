import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, Y,
    H, W, H2, W2,
    PHL, PWR,
    DEG2RAD, SCALE,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_nc = tl.program_id(1)

    rh = pid_h * BH + tl.arange(0, BH)          # output rows (padded space)
    valid_h = (rh >= PHL) & (rh < PHL + H)

    base_out = pid_nc * (H2 * W2)
    base_in = pid_nc * (H * W)

    rw0 = tl.zeros((BW,), tl.int32)
    while rw0 < W2:
        rw = rw0 + tl.arange(0, BW)
        sh = rh - PHL
        sw = rw - PWR
        valid_w = (sw >= 0) & (sw < W)
        valid = valid_h[:, None] & valid_w[None, :]

        xoff = base_in + sh[:, None] * W + sw[None, :]
        val = tl.load(X + xoff, mask=valid, other=0.0)
        out = val * DEG2RAD * SCALE

        yoff = base_out + rh[:, None] * W2 + rw[None, :]
        tl.store(Y + yoff, out)

        rw0 += BW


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
        phl = self.pad_height_1
        phr = self.pad_height_2
        pwl = self.pad_width_1
        pwr = self.pad_width_2
        H2 = H + phl + phr
        W2 = W + pwl + pwr

        x4 = x.reshape(N * C, H, W)
        out4 = torch.empty((N * C, H2, W2), dtype=x.dtype, device=x.device)

        DEG2RAD = math.pi / 180.0
        SCALE = self.radian_scaling

        BH = 8
        BW = 32
        grid = (triton.cdiv(H2, BH), N * C)
        _pad_deg2rad_kernel[grid](
            x4, out4,
            H, W, H2, W2,
            phl, pwr,
            DEG2RAD, SCALE,
            BH=BH, BW=BW,
            num_warps=1,
        )
        return out4.reshape(N, C, H2, W2)
