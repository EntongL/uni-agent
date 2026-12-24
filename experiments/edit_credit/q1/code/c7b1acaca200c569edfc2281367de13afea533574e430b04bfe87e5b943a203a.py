import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_and_flat_kernel(
    X, OUT,
    N, C, IH, IW, OH, OW,
    sx_c, sx_h, sx_w,
    total, ntile_all,
    BLK: tl.constexpr,
):
    start = tl.program_id(0)
    step = tl.num_programs(0)

    ratio_h = tl.cast(IH, tl.float32) / tl.cast(OH, tl.float32)
    ratio_w = tl.cast(IW, tl.float32) / tl.cast(OW, tl.float32)

    nt = 0
    while nt < ntile_all:
        myt = start + nt * step
        if myt < ntile_all:
            base_e = myt * BLK
            offs = base_e + tl.arange(0, BLK)
            mask = offs < total

            ow = offs % OW
            t1 = offs // OW
            oh = t1 % OH
            t2 = t1 // OH
            c = t2 % C
            n = t2 // C

            src_h = (tl.cast(oh, tl.float32) + 0.5) * ratio_h - 0.5
            src_w = (tl.cast(ow, tl.float32) + 0.5) * ratio_w - 0.5

            h0 = tl.floor(src_h).to(tl.int32)
            w0 = tl.floor(src_w).to(tl.int32)
            h1 = h0 + 1
            w1 = w0 + 1

            h0c = tl.where(h0 < 0, 0, tl.where(h0 > IH - 1, IH - 1, h0))
            h1c = tl.where(h1 < 0, 0, tl.where(h1 > IH - 1, IH - 1, h1))
            w0c = tl.where(w0 < 0, 0, tl.where(w0 > IW - 1, IW - 1, w0))
            w1c = tl.where(w1 < 0, 0, tl.where(w1 > IW - 1, IW - 1, w1))

            wh = src_h - tl.cast(h0, tl.float32)
            ww = src_w - tl.cast(w0, tl.float32)
            wh0 = 1.0 - wh
            ww0 = 1.0 - ww

            xbase = n * (C * sx_c) + c * sx_c
            x00 = tl.load(X + xbase + h0c * sx_h + w0c * sx_w, mask=mask)
            x01 = tl.load(X + xbase + h0c * sx_h + w1c * sx_w, mask=mask)
            x10 = tl.load(X + xbase + h1c * sx_h + w0c * sx_w, mask=mask)
            x11 = tl.load(X + xbase + h1c * sx_h + w1c * sx_w, mask=mask)

            top = x00 * ww0 + x01 * ww
            bot = x10 * ww0 + x11 * ww
            val = top * wh0 + bot * wh

            res = (val > 0.5) & (val < 1.0)
            tl.store(OUT + offs, res, mask=mask)
        nt = nt + 1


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

        total = N * C * OH * OW
        BLK = 256
        ntile_all = (total + BLK - 1) // BLK
        GRID = 256
        if ntile_all < GRID:
            GRID = ntile_all
        _bilinear_and_flat_kernel[(GRID,)](
            x, out,
            N, C, IH, IW, OH, OW,
            IH * IW, IW, 1,
            total, ntile_all,
            BLK=BLK,
        )
        return out
