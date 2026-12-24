import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, Y,
    C, H, W, W2,
    pwr, phr,
    DEG2RAD, SCALE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < total

    w2 = offs % W2
    t1 = (offs - w2) // W2
    h2 = t1 % H
    t2 = (t1 - h2) // H
    c = t2 % C
    n = (t2 - c) // C

    sh = h2 - phr
    sw = w2 - pwr

    valid_h = (sh >= 0) & (sh < H)
    valid_w = (sw >= 0) & (sw < W)
    valid = mask & valid_h & valid_w

    in_base = (n * C + c) * (H * W)
    xoff = in_base + sh * W + sw
    xoff = tl.where(valid, xoff, 0)
    val = tl.load(X + xoff, mask=valid, other=0.0)
    out = val * DEG2RAD * SCALE
    tl.store(Y + offs, out, mask=mask)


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

        BLOCK_SIZE = 1024
        total = N * C * H2 * W2
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            C, H, W, W2,
            pwr, phr,
            DEG2RAD, SCALE,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
