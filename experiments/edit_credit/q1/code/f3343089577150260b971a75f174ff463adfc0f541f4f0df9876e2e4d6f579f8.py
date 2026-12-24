import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


_DEG2RAD = math.pi / 180.0


@triton.jit
def _pad_kernel(x_ptr, out_ptr, B, C, H, W, out_h, out_w, pw1, ph1, total,
                NUM_PROGS, BS: tl.constexpr):
    pid0 = tl.program_id(0)
    for start in range(pid0 * BS, total, NUM_PROGS * BS):
        offs = start + tl.arange(0, BS)
        mask = offs < total
        ow = offs % out_w
        t = offs // out_w
        oh = t % out_h
        t = t // out_h
        c = t % C
        b = t // C
        iw = ow - pw1
        ih = oh - ph1
        inside = (iw >= 0) & (iw < W) & (ih >= 0) & (ih < H)
        xoff = ((b * C + c) * H + ih) * W + iw
        val = tl.load(x_ptr + xoff, mask=mask & inside, other=0.0)
        tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _deg2rad_mul_kernel(x_ptr, total, deg2rad, NUM_PROGS, BS: tl.constexpr):
    pid0 = tl.program_id(0)
    for start in range(pid0 * BS, total, NUM_PROGS * BS):
        offs = start + tl.arange(0, BS)
        mask = offs < total
        v = tl.load(x_ptr + offs, mask=mask)
        tl.store(x_ptr + offs, v * deg2rad, mask=mask)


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
        pw1, pw2 = self.pad_width_1, self.pad_width_2
        ph1, ph2 = self.pad_height_1, self.pad_height_2
        out_h = H + ph1 + ph2
        out_w = W + pw1 + pw2
        total = B * C * out_h * out_w
        BS = 1024
        NUM_PROGS = 256
        padded = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)
        _pad_kernel[(NUM_PROGS,)](
            x, padded, B, C, H, W, out_h, out_w, pw1, ph1, total, NUM_PROGS, BS=BS)
        _deg2rad_mul_kernel[(NUM_PROGS,)](
            padded, total, _DEG2RAD, NUM_PROGS, BS=BS)
        return padded * self.radian_scaling
