import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr,
    out_ptr,
    N,
    C,
    H,
    W,
    H_pad,
    W_pad,
    pad_height_1,
    pad_width_1,
    hw,
    chw,
    radian_scaling,
    deg2rad_const,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * chw

    valid = offs < total
    # flat output index -> (n, c, hp, wp)
    n = offs // chw
    rem = offs - n * chw
    c = rem // hw
    rem2 = rem - c * hw
    hp = rem2 // W_pad
    wp = rem2 - hp * W_pad

    # original (h, w) indices
    h = hp - pad_height_1
    w = wp - pad_width_1

    in_bounds = (h >= 0) & (h < H) & (w >= 0) & (w < W)
    src_valid = valid & in_bounds

    x_off = (n * C + c) * H * W + h * W + w
    x = tl.load(x_ptr + x_off, mask=src_valid, other=0.0)

    y = x * deg2rad_const * radian_scaling
    y = tl.where(src_valid, y, 0.0)

    tl.store(out_ptr + offs, y, mask=valid)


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
        H_pad = H + self.pad_height_1 + self.pad_height_2
        W_pad = W + self.pad_width_1 + self.pad_width_2

        out = torch.empty((N, C, H_pad, W_pad), dtype=x.dtype, device=x.device)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)

        hw = H_pad * W_pad
        chw = C * hw
        total = N * chw

        deg2rad_const = math.pi / 180.0

        # grid of programs over the whole flattened output tensor (no min() wrapper).
        # ceil(total/BLOCK_SIZE); keep well under 65535.
        BLOCK_SIZE = 256
        n_programs = (total + BLOCK_SIZE - 1) // BLOCK_SIZE

        _pad_deg2rad_kernel[(n_programs,)](
            x_flat,
            out_flat,
            N,
            C,
            H,
            W,
            H_pad,
            W_pad,
            self.pad_height_1,
            self.pad_width_1,
            hw,
            chw,
            self.radian_scaling,
            deg2rad_const,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
