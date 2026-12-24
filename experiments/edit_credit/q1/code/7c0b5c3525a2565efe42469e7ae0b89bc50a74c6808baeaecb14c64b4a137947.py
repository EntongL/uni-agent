import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, Y,
    N, C, H, W, H2, W2,
    pwr, phr,
    DEG2RAD, SCALE,
    BN: tl.constexpr, BC: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    rn = pid_n * BN + tl.arange(0, BN)
    rc = pid_c * BC + tl.arange(0, BC)
    rh = pid_h * BH + tl.arange(0, BH)
    rw = pid_w * BW + tl.arange(0, BW)

    sh = rh - phr
    sw = rw - pwr
    valid = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    off = ((rn * C + rc) * H + sh) * W + sw
    val = tl.load(X + off, mask=valid, other=0.0)
    out = val * DEG2RAD * SCALE

    yoff = ((rn * C + rc) * H2 + rh) * W2 + rw
    tl.store(Y + yoff, out)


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
        H2 = H + self.pad_height_1 + phr
        W2 = W + self.pad_width_1 + pwr

        out = torch.empty((N, C, H2, W2), dtype=x.dtype, device=x.device)

        DEG2RAD = math.pi / 180.0
        SCALE = self.radian_scaling

        grid = (N, C, triton.cdiv(H2, 8), triton.cdiv(W2, 32))
        _pad_deg2rad_kernel[grid](
            x, out,
            N, C, H, W, H2, W2,
            pwr, phr,
            DEG2RAD, SCALE,
            BN=1, BC=1, BH=8, BW=32,
        )
        return out
