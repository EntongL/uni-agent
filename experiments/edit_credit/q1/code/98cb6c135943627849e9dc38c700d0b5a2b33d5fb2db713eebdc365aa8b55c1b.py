import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, out_ptr,
    B, C,
    H_in, W_in, H_out, W_out,
    ph1, ph2, pw1, pw2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    deg2rad = 0.017453292519943295
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H_out * W_out
    mask = offs < total

    w = offs % W_out
    hw = offs // W_out
    h = hw % H_out
    bc = hw // H_out
    c = bc % C
    b = bc // C

    h_in = h - ph1
    w_in = w - pw1
    inside = (h_in >= 0) & (h_in < H_in) & (w_in >= 0) & (w_in < W_in)

    # linear index into x: ((b*C + c)*H_in + h_in)*W_in + w_in
    lin_in = ((b * C + c) * H_in + h_in) * W_in + w_in
    val = tl.load(x_ptr + lin_in, mask=mask & inside, other=0.0)
    res = tl.where(inside, val * deg2rad * radian_scaling, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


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
        H_out = H_in + self.pad_height_1 + self.pad_height_2
        W_out = W_in + self.pad_width_1 + self.pad_width_2
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        total = B * C * H_out * W_out
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            B, C,
            H_in, W_in, H_out, W_out,
            self.pad_height_1, self.pad_height_2,
            self.pad_width_1, self.pad_width_2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
