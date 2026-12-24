import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reflect1d(v, L):
    # F.pad(mode="reflect") 1-D coordinate map.
    # L >= 1 (interior length).  Mirrors about the endpoints; period = 2*(L-1).
    period = 2 * (L - 1)
    if period > 0:
        # v can be negative (pad region) or >= L (far pad); fold into [0, L-1].
        m = tl.fmod(v, period)
        m = tl.where(m < 0, m + period, m)
        idx = tl.where(m > L - 1, period - m, m)
        return idx
    # L == 1: reflect collapses to the single element 0.
    return tl.zeros((), tl.int32)


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    pw1, pw2, ph1, ph2,
    scaling,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    # out = radian_scaling * deg2rad(F.pad(x, (pw1,pw2,ph1,ph2), mode="reflect"))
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

    # reflect index for interior coords (B and C never padded -> b,c in range)
    ri = _reflect1d(ih, H)
    rj = _reflect1d(iw, W)

    xflat = ((b * C + c) * H + ri) * W + rj
    xval = tl.load(x_ptr + xflat, mask=mask, other=0.0)

    out = xval * scaling  # deg2rad * radian_scaling == * scaling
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
