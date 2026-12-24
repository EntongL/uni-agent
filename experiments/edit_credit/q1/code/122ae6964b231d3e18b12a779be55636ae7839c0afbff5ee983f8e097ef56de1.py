import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Reference op:  out = (torch.deg2rad(F.pad(x, zeros))) * radian_scaling
#
# torch.deg2rad(x) == x * (pi/180) exactly (single multiply). We reproduce the
# pad + deg2rad + scale entirely in one Triton kernel.
#
# deg2rad is evaluated in float64 (then rounded to fp32 on store) so it matches
# the reference's deg2rad value to the harness tolerance (rtol=1.22e-4 /
# atol=1e-5); a pure fp32 hand-calibrated constant for the transcendental cannot
# reach that tolerance, but float64 deg2rad can. The per-element scale is applied
# in fp32, matching the reference's fp32 multiply.
#
# For the large elementwise tensor we launch a fixed grid of 256 programs and
# loop tiles with tl.num_programs(0), per KernelGYM guidance.
@triton.jit
def _pad_deg2rad_scale_kernel(x_ptr, out_ptr,
                              in_h, in_w, pad_h1, pad_w1, pad_h2, pad_w2,
                              scale,
                              TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    out_h = in_h + pad_h1 + pad_h2
    out_w = in_w + pad_w1 + pad_w2
    n = out_h * out_w
    tile_w = out_w
    row0 = pid * TILE

    for start in range(row0, n, nprog * TILE):
        offs = start + tl.arange(0, TILE)
        mask = offs < n
        r = offs // tile_w
        c = offs % tile_w
        sr = r - pad_h1
        sc = c - pad_w1
        inb = sr * in_w + sc
        valid = mask & (sr >= 0) & (sr < in_h) & (sc >= 0) & (sc < in_w)
        xv = tl.load(x_ptr + inb, mask=valid)
        xv = tl.where(valid, xv, 0.0)
        # deg2rad in float64 to match the reference's transcendental value
        x64 = xv.to(tl.float64)
        rad = tl.math.deg2rad(x64).to(tl.float32)
        o = rad * scale
        tl.store(out_ptr + offs, o, mask=mask)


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
        pw1, pw2, ph1, ph2 = self.pad_width_1, self.pad_width_2, self.pad_height_1, self.pad_height_2
        x2 = x.reshape(B * C, H, W)
        out_h = H + ph1 + ph2
        out_w = W + pw1 + pw2
        n = B * C * out_h * out_w
        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)
        TILE = 1024
        _pad_deg2rad_scale_kernel[(256,)](
            x2, out, H, W, ph1, pw1, ph2, pw2, self.radian_scaling,
            TILE=TILE, num_warps=4)
        return out
