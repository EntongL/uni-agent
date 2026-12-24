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
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_nc = tl.program_id(1)
    pid_w = tl.program_id(2)

    rn = pid_nc // C
    rc = pid_nc - rn * C

    rh = pid_h * BH + tl.arange(0, BH)
    rw = pid_w * BW + tl.arange(0, BW)

    sh = rh - phr
    sw = rw - pwr
    valid_h = tl.where((sh >= 0) & (sh < H), 1, 0)
    valid_w = tl.where((sw >= 0) & (sw < W), 1, 0)
    valid = valid_h[:, None] * valid_w[None, :]

    # load shape (BH, BW)
    base_in = (rn * C + rc) * H * W
    xoff = base_in + sh[:, None] * W + sw[None, :]
    val = tl.load(X + xoff, mask=valid, other=0.0)
    out = val * DEG2RAD * SCALE

    base_out = (rn * C + rc) * H2 * W2
    yoff = base_out + rh[:, None] * W2 + rw[None, :]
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

        BH = 8
        BW = 32
        grid = (triton.cdiv(H2, BH), N * C, triton.cdiv(W2, BW))
        _pad_deg2rad_kernel[grid](
            x, out,
            N, C, H, W, H2, W2,
            pwr, phr,
            DEG2RAD, SCALE,
            BH=BH, BW=BW,
        )
        return out
