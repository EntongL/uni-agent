import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reflect1d(v, L):
    # F.pad(mode="reflect") 1-D coordinate map for the pad region used here.
    # v in [-ph, L-1+ph] with small ph (< L, and L = H or W >= 128), so:
    #   v < 0      -> -v
    #   0 <= v < L -> v
    #   v >= L     -> 2*(L-1) - v
    # L >= 1; for L == 1 the tensor is a single column/row -> index 0.
    lo = tl.where(v < 0, -v, v)
    hi = 2 * (L - 1) - v
    idx = tl.where(v >= L, hi, lo)
    idx = tl.where(L == 1, 0, idx)
    return idx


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

    # reflect index for interior coords (B and C are never padded -> b,c in range)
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
