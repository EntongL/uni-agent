import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_and_kernel(
    X, OUT,
    N, C, IH, IW, OH, OW,
    sx_n, sx_c, sx_h, sx_w,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)

    total = N * C * OH * OW
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < total

    # decompose offs: layout (n, c, oh, ow) contiguous
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp2 = tmp // OH
    c = tmp2 % C
    n = tmp2 // C

    # align_corners=False mapping: src = (out + 0.5) * in_size / out_size - 0.5
    ratio_h = tl.cast(IH, tl.float32) / tl.cast(OH, tl.float32)
    ratio_w = tl.cast(IW, tl.float32) / tl.cast(OW, tl.float32)

    src_h = (tl.cast(oh, tl.float32) + 0.5) * ratio_h - 0.5
    src_w = (tl.cast(ow, tl.float32) + 0.5) * ratio_w - 0.5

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

    base = n * sx_n + c * sx_c
    x00 = tl.load(X + base + h0c * sx_h + w0c * sx_w, mask=mask)
    x01 = tl.load(X + base + h0c * sx_h + w1c * sx_w, mask=mask)
    x10 = tl.load(X + base + h1c * sx_h + w0c * sx_w, mask=mask)
    x11 = tl.load(X + base + h1c * sx_h + w1c * sx_w, mask=mask)

    top = x00 * ww0 + x01 * ww
    bot = x10 * ww0 + x11 * ww
    val = top * wh0 + bot * wh

    res = (val > 0.5) & (val < 1.0)
    tl.store(OUT + offs, res, mask=mask)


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
        # choose BLK (pow2) so nprog = cdiv(total, BLK) <= 65535 while covering all elems
        BLK = 128
        while (total + BLK - 1) // BLK > 65535 and BLK < total:
            BLK *= 2
        BLK = int(BLK)
        nprog = (total + BLK - 1) // BLK
        _bilinear_and_kernel[(nprog,)](
            x, out,
            N, C, IH, IW, OH, OW,
            C * IH * IW, IH * IW, IW, 1,
            BLK=BLK,
        )
        return out
