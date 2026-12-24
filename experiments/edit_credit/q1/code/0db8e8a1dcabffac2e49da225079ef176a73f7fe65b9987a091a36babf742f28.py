import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, y_ptr,
    H, W, C, N,
    out_h0, out_w0,
    out_h, out_w,
    deg2rad_const,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    total = out_h * out_w

    valid = offs < total
    offs = tl.where(valid, offs, 0)

    # per-element flat index in float64 (exact for these magnitudes, no overflow)
    f = offs.to(tl.float64)
    Wf = W.to(tl.float64)
    Hf = H.to(tl.float64)
    Cf = C.to(tl.float64)
    h0f = out_h0.to(tl.float64)
    w0f = out_w0.to(tl.float64)

    c = f % Wf
    hw = f // Wf
    r = hw % Hf
    b = hw // Hf

    src_r = r - h0f
    src_c = c - w0f
    inside = (src_r >= 0.0) & (src_r < Hf) & (src_c >= 0.0) & (src_c < Wf) & valid

    src_idx = (b * (Cf * Hf * Wf) + (src_r * Wf + src_c)).to(tl.int32)

    x = tl.load(x_ptr + src_idx, mask=inside, other=0.0)
    val = tl.where(inside, x * deg2rad_const, 0.0)

    tl.store(y_ptr + offs, val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        deg2rad_const = (180.0 / math.pi) * self.radian_scaling
        N, C, H, W = x.shape
        out_h = H + self.pad_height_1 + self.pad_height_2
        out_w = W + self.pad_width_1 + self.pad_width_2
        y = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        total = N * C * out_h * out_w
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, y, H, W, C, N,
            self.pad_height_1, self.pad_width_1,
            out_h, out_w,
            deg2rad_const,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
