import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


_DEG2RAD = math.pi / 180.0


@triton.jit
def _pad_deg2rad_kernel(
    X, Out,
    B, C, H, W, Hout, Wout,
    pw1, ph1,
    scalar,
    BLOCK_W: tl.constexpr,
):
    # grid: (Hout, B * C) ; each program handles one output row for one (b,c)
    i = tl.program_id(0)
    bc = tl.program_id(1)
    src_i = i - ph1
    j = tl.arange(0, BLOCK_W)
    out_mask = j < Wout
    optr = Out + ((bc * Hout) + i) * Wout
    if (src_i >= 0) & (src_i < H):
        xptr = X + (bc * H + src_i) * W
        in_j = j - pw1
        in_mask = (in_j >= 0) & (in_j < W)
        vals = tl.load(xptr + in_j, mask=in_mask, other=0.0) * scalar
        tl.store(optr + j, vals, mask=out_mask)
    else:
        tl.store(optr + j, tl.zeros([BLOCK_W], dtype=Out.dtype), mask=out_mask)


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
        pw1 = self.pad_width_1
        ph1 = self.pad_height_1
        Hout = H + ph1 + self.pad_height_2
        Wout = W + pw1 + self.pad_width_2
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)
        scalar = _DEG2RAD * self.radian_scaling
        BLOCK_W = triton.next_power_of_2(Wout)
        grid = (Hout, B * C)
        _pad_deg2rad_kernel[grid](
            x, out, B, C, H, W, Hout, Wout, pw1, ph1, scalar,
            BLOCK_W=BLOCK_W,
        )
        return out
