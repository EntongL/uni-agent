import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    pw1, pw2, ph1, ph2,
    radian_scaling,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    # out = radian_scaling * deg2rad(F.pad(x, (pw1,pw2,ph1,ph2)))
    # deg2rad(x) == x * (pi/180).  Reference: deg2rad(x) * radian_scaling.
    # We fold both factors into one scalar multiplier.
    # x is contiguous (B, C, H, W).  out is (B, C, H+ph1+ph2, W+pw1+pw2).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    OH = H + ph1 + ph2
    OW = W + pw1 + pw2
    cwh = C * OH * OW

    b = offs // cwh
    r = offs % cwh
    c = r // (OH * OW)
    r2 = r % (OH * OW)
    oh = r2 // OW
    ow = r2 % OW

    ih = oh - ph1
    iw = ow - pw1

    inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
    valid = mask & inside

    xflat = ((b * C + c) * H + ih) * W + iw
    xval = tl.load(x_ptr + xflat, mask=valid, other=0.0)
    xval = tl.where(inside, xval, 0.0)

    # deg2rad(x) * radian_scaling == x * (pi/180) * radian_scaling
    out = xval * 0.017453292519943295 * radian_scaling
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = int(pad_width_1)
        self.pad_height_1 = int(pad_height_1)
        self.pad_width_2 = int(pad_width_2)
        self.pad_height_2 = int(pad_height_2)
        self.radian_scaling = float(radian_scaling)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        pw1 = self.pad_width_1
        pw2 = self.pad_width_2
        ph1 = self.pad_height_1
        ph2 = self.pad_height_2
        OH = H + ph1 + ph2
        OW = W + pw1 + pw2
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        total = B * C * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            B, C, H, W,
            pw1, pw2, ph1, ph2,
            self.radian_scaling,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
