import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, Y,
    N, C, H, W,
    H2, W2,
    pwl, phl, pwr, phr,
    DEG2RAD, SCALE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_SIZE
    offs = row_start + tl.arange(0, BLOCK_SIZE)
    n2c = N * C
    total = n2c * H2 * W2

    mask = offs < total

    # Decompose linear index into (n, c, h2, w2)
    rem = offs
    w2 = rem % W2
    rem = rem // W2
    h2 = rem % H2
    rem = rem // H2
    c = rem % C
    n = rem // C

    src_w = w2 - pwr
    src_h = h2 - phr
    valid = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)

    xsrc = (n * C + c) * H * W + src_h * W + src_w
    xsrc = tl.where(valid, xsrc, 0)

    val = tl.load(X + xsrc, mask=mask & valid, other=0.0)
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
        pwl = self.pad_width_1
        pwr = self.pad_width_2
        phl = self.pad_height_1
        phr = self.pad_height_2
        H2 = H + phl + phr
        W2 = W + pwl + pwr

        out = torch.empty((N, C, H2, W2), dtype=x.dtype, device=x.device)

        DEG2RAD = math.pi / 180.0
        SCALE = self.radian_scaling

        BLOCK_SIZE = 256
        total = N * C * H2 * W2
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            N, C, H, W,
            H2, W2,
            pwl, phl, pwr, phr,
            DEG2RAD, SCALE,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
