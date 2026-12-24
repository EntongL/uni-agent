import torch
import torch.nn as nn
import triton
import triton.language as tl


# Bilinear interp (F.interpolate mode=bilinear) fused with logical_and(x>0.5, x<1.0) -> bool.
# Torch align_corners=False in_coord = (out_coord + 0.5) * S - 0.5, S = in_size / out_size.
# Each program: [BLK_OH, BLK_OW] spatial tile for one (n, c) plane.
# y-geom per row, x-geom per col. Nested lerp ordering matches torch SpatialBilinear.
@triton.jit
def _bilinear_bool_kernel(
    in_ptr, out_ptr,
    nH, nW,
    NH, NW,
    Sy, Sx,
    HfW, WfH,  # (nH-1)/(NH-1), (nW-1)/(NW-1) for align_corners=True branch
    BLK_OH: tl.constexpr,
    BLK_OW: tl.constexpr,
    MODE: tl.constexpr,  # 1 = align_corners False
):
    pid_oh = tl.program_id(0)
    pid_ow = tl.program_id(1)
    pid_nc = tl.program_id(2)

    rOH = tl.arange(0, BLK_OH)
    rOW = tl.arange(0, BLK_OW)
    oh = pid_oh * BLK_OH + rOH          # [BLK_OH]
    ow = pid_ow * BLK_OW + rOW          # [BLK_OW]

    base = in_ptr + pid_nc.to(tl.int64) * (nH * nW)
    obase = out_ptr + pid_nc.to(tl.int64) * (NH * NW)

    if MODE == 1:
        sy = (oh.to(tl.float32) + 0.5) * Sy - 0.5     # [BLK_OH]
        sx = (ow.to(tl.float32) + 0.5) * Sx - 0.5     # [BLK_OW]
    else:
        sy = oh.to(tl.float32) * HfW
        sx = ow.to(tl.float32) * WfH

    iy0 = tl.floor(sy).to(tl.int32)
    ix0 = tl.floor(sx).to(tl.int32)
    iy0 = tl.maximum(tl.minimum(iy0, nH - 1), 0)
    ix0 = tl.maximum(tl.minimum(ix0, nW - 1), 0)
    iy1 = tl.minimum(iy0 + 1, nH - 1)
    ix1 = tl.minimum(ix0 + 1, nW - 1)

    wy = sy - iy0.to(tl.float32)        # [BLK_OH]
    wx = sx - ix0.to(tl.float32)        # [BLK_OW]

    row0 = iy0.to(tl.int64)[:, None] * nW + tl.zeros((BLK_OH, 1), tl.int64)
    row1 = iy1.to(tl.int64)[:, None] * nW + tl.zeros((BLK_OH, 1), tl.int64)
    col0 = ix0.to(tl.int64)[None, :] + tl.zeros((1, BLK_OW), tl.int64)
    col1 = ix1.to(tl.int64)[None, :] + tl.zeros((1, BLK_OW), tl.int64)

    topL = tl.load(base + row0 + col0)
    topR = tl.load(base + row0 + col1)
    botL = tl.load(base + row1 + col0)
    botR = tl.load(base + row1 + col1)

    # torch ordering: lerp over x first (per row), then lerp over y.
    wxc = wx[None, :]                                  # [1,BLK_OW]
    wyt = wy[:, None]                                  # [BLK_OH,1]
    top = topL + (topR - topL) * wxc                   # [BLK_OH,BLK_OW]
    bot = botL + (botR - botL) * wxc
    interp = top + (bot - top) * wyt

    res = ((interp > 0.5) & (interp < 1.0)).to(tl.int8)

    orow = oh.to(tl.int64)[:, None] * NW + tl.zeros((BLK_OH, 1), tl.int64)
    ocol = ow.to(tl.int64)[None, :] + tl.zeros((1, BLK_OW), tl.int64)
    tl.store(obase + orow + ocol, res)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.interpolate_shape = interpolate_shape
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners

    def forward(self, x):
        n, c, H, W = x.shape
        NH = int(self.interpolate_shape[0])
        NW = int(self.interpolate_shape[1])

        mode = 1 if (self.interpolate_align_corners is False) else 0
        Sy = float(H) / float(NH)
        Sx = float(W) / float(NW)
        HfW = (H - 1) / (NH - 1)
        WfH = (W - 1) / (NW - 1)

        xf = x.contiguous()
        if xf.dtype != torch.float32:
            xf = xf.to(torch.float32)
        out = torch.empty((n, c, NH, NW), dtype=torch.int8, device=x.device)

        BLK_OH = 16
        BLK_OW = 16
        grid = (triton.cdiv(NH, BLK_OH), triton.cdiv(NW, BLK_OW), n * c)
        _bilinear_bool_kernel[grid](
            xf, out, H, W, NH, NW, Sy, Sx, HfW, WfH,
            BLK_OH=BLK_OH, BLK_OW=BLK_OW, MODE=mode,
        )
        return out.view(torch.bool)
