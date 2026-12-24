import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: F.pad(x,(pwl,pwr,phl,phr)) -> deg2rad -> * radian_scaling
#   out[rh, rw] = x[rh-phl, rw-pwl] * (pi/180) * radian_scaling   (0 in halo)
# X is x viewed as (NC, H, W) so that the inner two dims have strides (W, 1).
@triton.jit
def _pad_deg2rad_kernel(
    X, Y,
    H, W, H2, W2,
    PHL, PWR,
    DEG2RAD, SCALE,
    BH: tl.constexpr, BW: tl.constexpr,
):
    nc = tl.program_id(0)
    h0 = tl.program_id(1) * BH
    w0 = tl.program_id(2) * BW

    rh = h0 + tl.arange(0, BH)
    rw = w0 + tl.arange(0, BW)

    sh = rh - PHL
    sw = rw - PWR
    valid_h = (sh >= 0) & (sh < H)
    valid_w = (sw >= 0) & (sw < W)
    valid = valid_h[:, None] & valid_w[None, :]

    xoff = nc * (H * W) + sh[:, None] * W + sw[None, :]
    val = tl.load(X + xoff, mask=valid, other=0.0)
    out = val * DEG2RAD * SCALE

    yoff = nc * (H2 * W2) + rh[:, None] * W2 + rw[None, :]
    tl.store(Y + yoff, out)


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
        phl = self.pad_height_1
        phr = self.pad_height_2
        pwl = self.pad_width_1
        pwr = self.pad_width_2
        H2 = H + phl + phr
        W2 = W + pwl + pwr
        NC = N * C

        # (NC, H, W): row stride H*W, col stride W  -- matches the kernel offsets.
        x3d = x.reshape(NC, H, W)
        x_flat = x3d.reshape(-1)
        out_flat = torch.empty((NC * H2 * W2,), dtype=x.dtype, device=x.device)

        DEG2RAD = math.pi / 180.0
        SCALE = self.radian_scaling

        BH = 8
        BW = 64
        grid = (NC, triton.cdiv(H2, BH), triton.cdiv(W2, BW))
        _pad_deg2rad_kernel[grid](
            x_flat, out_flat,
            H, W, H2, W2,
            phl, pwr,
            DEG2RAD, SCALE,
            BH=BH, BW=BW,
            num_warps=2,
        )
        return out_flat.reshape(N, C, H2, W2)
