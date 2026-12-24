import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X,
    OUT,
    B, C, H_in, W_in, H_out, W_out,
    ph1, pw1, ph2, pw2,
    deg2rad, scaling,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    total = B * C * H_out * W_out
    mask = offs < total

    # unravel linear index (row-major: b, c, h, w)
    w = offs % W_out
    hw = offs // W_out
    h = hw % H_out
    bc = hw // H_out
    c = bc % C
    b = bc // C

    h_src = h - ph1
    w_src = w - pw1
    inb = (h_src >= 0) & (h_src < H_in) & (w_src >= 0) & (w_src < W_in)
    inb = mask & inb

    lin = (((b * C + c) * H_in + h_src) * W_in + w_src)
    lin = tl.where(inb, lin, 0)
    xv = tl.load(X + lin, mask=inb, other=0.0)
    yv = xv * deg2rad * scaling
    tl.store(OUT + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        ph1 = self.pad_height_1
        ph2 = self.pad_height_2
        pw1 = self.pad_width_1
        pw2 = self.pad_width_2
        H_out = H_in + ph1 + ph2
        W_out = W_in + pw1 + pw2

        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)
        deg2rad = math.pi / 180.0
        scaling = float(self.radian_scaling)

        BLOCK_SIZE = 256
        total = B * C * H_out * W_out
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            B, C, H_in, W_in, H_out, W_out,
            ph1, pw1, ph2, pw2,
            deg2rad, scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
