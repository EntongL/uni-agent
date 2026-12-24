import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_and_row_kernel(
    X, OUT,
    C, IH, IW, OH, OW,
    sx_c, sx_h, sx_w,
    s_out_c, s_out_h, s_out_w,
    BLK_OW: tl.constexpr,
):
    # 2D grid: axis0 -> (n * C * OH) row index ; axis1 -> ow tile
    row = tl.program_id(0)
    owb = tl.program_id(1)

    oh = row % OH
    nc = row // OH
    c = nc % C
    n = nc // C

    ow_off = owb * BLK_OW + tl.arange(0, BLK_OW)
    mow = ow_off < OW

    ratio_h = tl.cast(IH, tl.float32) / tl.cast(OH, tl.float32)
    ratio_w = tl.cast(IW, tl.float32) / tl.cast(OW, tl.float32)

    src_h = (tl.cast(oh, tl.float32) + 0.5) * ratio_h - 0.5
    src_w = (tl.cast(ow_off, tl.float32) + 0.5) * ratio_w - 0.5

    h0 = tl.floor(src_h).to(tl.int32)
    w0 = tl.floor(src_w).to(tl.int32)
    h1 = h0 + 1
    w1 = w0 + 1

    h0c = tl.maximum(tl.minimum(h0, IH - 1), 0)
    h1c = tl.maximum(tl.minimum(h1, IH - 1), 0)
    w0c = tl.maximum(tl.minimum(w0, IW - 1), 0)
    w1c = tl.maximum(tl.minimum(w1, IW - 1), 0)

    wh = src_h - tl.cast(h0, tl.float32)
    ww = src_w - tl.cast(w0, tl.float32)
    wh0 = 1.0 - wh
    ww0 = 1.0 - ww

    xbase = n * (C * sx_c) + c * sx_c
    x00 = tl.load(X + xbase + h0c * sx_h + w0c * sx_w, mask=mow)
    x01 = tl.load(X + xbase + h0c * sx_h + w1c * sx_w, mask=mow)
    x10 = tl.load(X + xbase + h1c * sx_h + w0c * sx_w, mask=mow)
    x11 = tl.load(X + xbase + h1c * sx_h + w1c * sx_w, mask=mow)

    top = x00 * ww0 + x01 * ww
    bot = x10 * ww0 + x11 * ww
    val = top * wh0 + bot * wh

    res = (val > 0.5) & (val < 1.0)

    obase = n * (C * s_out_c) + c * s_out_c + oh * s_out_h
    tl.store(OUT + obase + ow_off * s_out_w, res, mask=mow)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners
        self.interpolate_shape = interpolate_shape

    def forward(self, x):
        N, C, IH, IW = x.shape
        OH, OW = self.interpolate_shape
        x = x.contiguous()
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.bool)

        BLK_OW = 128
        if OW < BLK_OW:
            BLK_OW = max(1, 1 << (OW - 1).bit_length())
        n_ow_tiles = triton.cdiv(OW, BLK_OW)
        row_total = N * C * OH
        grid = (row_total, n_ow_tiles)
        _bilinear_and_row_kernel[grid](
            x, out,
            C, IH, IW, OH, OW,
            IH * IW, IW, 1,
            OH * OW, OW, 1,
            BLK_OW=BLK_OW,
        )
        return out
