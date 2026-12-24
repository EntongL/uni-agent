import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, Y,
    B, C, H_in, W_in,
    pw1, pw2, ph1, ph2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H_in * W_in
    mask = offs < total

    # linear -> (b, c, h_in, w_in)  contiguous NCHW input
    w_in = offs % W_in
    h_in = (offs // W_in) % H_in
    bc = offs // (W_in * H_in)
    c = bc % C
    b = bc // C

    out_w = w_in + pw1
    out_h = h_in + ph1

    W_out = W_in + pw1 + pw2
    H_out = H_in + ph1 + ph2
    out_idx = b * (C * H_out * W_out) + c * (H_out * W_out) + out_h * W_out + out_w

    val = tl.load(X + offs, mask=mask)
    val = val * (3.141592653589793 / 180.0)
    val = val * radian_scaling
    tl.store(Y + out_idx, val, mask=mask)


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
        pw1, pw2 = self.pad_width_1, self.pad_width_2
        ph1, ph2 = self.pad_height_1, self.pad_height_2
        W_out = W_in + pw1 + pw2
        H_out = H_in + ph1 + ph2

        y = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        y.zero_()

        total = B * C * H_in * W_in
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_deg2rad_kernel[grid](
            x, y,
            B, C, H_in, W_in,
            pw1, pw2, ph1, ph2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
