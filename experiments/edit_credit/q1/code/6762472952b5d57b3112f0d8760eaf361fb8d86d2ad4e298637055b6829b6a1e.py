import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_and_kernel(
    X, OUT,
    nC, Hi, Wi, Ho, Wo,
    sx_h, sy_w, oxh, oyw,
    NH, NW,
    BLK_H: tl.constexpr, BLK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_nc = tl.program_id(2)

    n = pid_nc // nC
    c = pid_nc % nC

    h0 = pid_h * BLK_H
    w0 = pid_w * BLK_W

    # block coordinate vectors
    hh = h0 + tl.arange(0, BLK_H)
    ww = w0 + tl.arange(0, BLK_W)

    # align_corners=False inverse map: src = (dst+0.5)*scale - 0.5
    # scale_in = Hi/Ho, scale_w = Wi/Wo
    sh = Hi / Ho
    sw = Wi / Wo

    src_h = (hh + 0.5) * sh - 0.5
    src_w = (ww + 0.5) * sw - 0.5

    h0f = tl.floor(src_h).to(tl.int32)
    w0f = tl.floor(src_w).to(tl.int32)
    fh = src_h - h0f.to(tl.float32)
    fw = src_w - w0f.to(tl.float32)

    h1f = h0f + 1
    w1f = w0f + 1

    # clamp to valid range
    h0c = tl.minimum(tl.maximum(h0f, 0), Hi - 1)
    h1c = tl.minimum(tl.maximum(h1f, 0), Hi - 1)
    w0c = tl.minimum(tl.maximum(w0f, 0), Wi - 1)
    w1c = tl.minimum(tl.maximum(w1f, 0), Wi - 1)

    base = X + (n * nC + c) * Hi * Wi

    # 2D tiles: [BLK_H, BLK_W]
    ptr00 = base + (h0c[:, None] * Wi + w0c[None, :])
    ptr01 = base + (h0c[:, None] * Wi + w1c[None, :])
    ptr10 = base + (h1c[:, None] * Wi + w0c[None, :])
    ptr11 = base + (h1c[:, None] * Wi + w1c[None, :])

    mh = hh < Ho
    mw = ww < Wo
    mask2d = mh[:, None] & mw[None, :]

    i00 = tl.load(ptr00, mask=mask2d, other=0.0)
    i01 = tl.load(ptr01, mask=mask2d, other=0.0)
    i10 = tl.load(ptr10, mask=mask2d, other=0.0)
    i11 = tl.load(ptr11, mask=mask2d, other=0.0)

    fhw = fh[:, None]
    fww = fw[None, :]

    top = i00 * (1.0 - fww) + i01 * fww
    bot = i10 * (1.0 - fww) + i11 * fww
    val = top * (1.0 - fhw) + bot * fhw

    res = (val > 0.5) & (val < 1.0)

    optr = OUT + (n * nC + c) * Ho * Wo + (hh[:, None] * Wo + ww[None, :])
    tl.store(optr, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners
        self.interpolate_shape = interpolate_shape

    def forward(self, x):
        N, C, Hi, Wi = x.shape
        Ho, Wo = self.interpolate_shape

        x = x.contiguous()
        out = torch.empty((N, C, Ho, Wo), device=x.device, dtype=torch.bool)

        BLK_H = 32
        BLK_W = 32
        NH = triton.cdiv(Ho, BLK_H)
        NW = triton.cdiv(Wo, BLK_W)
        grid = (NH, NW, N * C)

        _bilinear_and_kernel[grid](
            x, out,
            C, Hi, Wi, Ho, Wo,
            0, 0, 0, 0,
            NH, NW,
            BLK_H=BLK_H, BLK_W=BLK_W,
        )
        return out
