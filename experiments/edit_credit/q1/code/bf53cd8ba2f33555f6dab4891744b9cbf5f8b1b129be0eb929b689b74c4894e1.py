import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

_DEG2RAD = 180.0 / math.pi


@triton.jit
def _pad_deg2rad_kernel(X, Out,
                        H, W,
                        HW,
                        HWout,
                        deg2rad,
                        radian_scaling,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = HW * HWout
    mask = offs < total
    b = offs // HWout
    r = offs % HWout
    oh = r // W
    ow = r % W
    ih = oh - 1
    iw = ow - 1
    inside = (ih >= 0) & (iw >= 0) & (ih < H) & (iw < W)
    xval = tl.load(X + ((b * H + ih) * W + iw), mask=mask & inside, other=0.0)
    yval = tl.where(inside, xval, 0.0)
    yval = yval * deg2rad
    yval = yval * radian_scaling
    tl.store(Out + offs, yval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H, W = x.shape
        Hout = H + self.pad_height_1 + self.pad_height_2
        Wout = W + self.pad_width_1 + self.pad_width_2
        x2d = x.view(B * C, H, W)
        out = torch.empty((B, C, Hout, Wout), device=x.device, dtype=x.dtype)
        out2d = out.view(B * C, Hout, Wout)
        HW = H * W
        HWout = Hout * Wout
        total = B * C * HWout
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](x2d, out2d, H, W, HW, HWout, _DEG2RAD, self.radian_scaling, BLOCK_SIZE=BLOCK_SIZE)
        return out
