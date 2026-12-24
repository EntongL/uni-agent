import torch
import torch.nn as nn
import triton
import triton.language as tl


# Bilinear downsample-interp fused with logical_and(gt 0.5, lt 1.0) -> bool.
# Each program handles a [BLK_OH, BLK_OW] spatial tile for one (n, c) plane.
# y-geometry depends only on row (oh); x-geometry only on col (ow). Outer forms.
@triton.jit
def _bilinear_bool_kernel(
    in_ptr, out_ptr,
    nH, nW,
    NH, NW,
    S,
    BLK_OH: tl.constexpr,
    BLK_OW: tl.constexpr,
    MODE: tl.constexpr,  # 1 = align_corners False (scale form)
):
    pid_oh = tl.program_id(0)
    pid_ow = tl.program_id(1)
    pid_nc = tl.program_id(2)

    rOH = tl.arange(0, BLK_OH)
    rOW = tl.arange(0, BLK_OW)
    oh = pid_oh * BLK_OH + rOH          # [BLK_OH]
    ow = pid_ow * BLK_OW + rOW          # [BLK_OW]

    base = in_ptr + (pid_nc.to(tl.int64)) * (nH * nW)
    obase = out_ptr + (pid_nc.to(tl.int64)) * (NH * NW)

    if MODE == 1:
        sy = ((2.0 * oh.to(tl.float32) + 1.0) - 0.5) * S - 0.5   # [BLK_OH]
        sx = ((2.0 * ow.to(tl.float32) + 1.0) - 0.5) * S - 0.5   # [BLK_OW]
    else:
        sy = oh.to(tl.float32) * ((nH - 1) / (NH - 1))
        sx = ow.to(tl.float32) * ((nW - 1) / (NW - 1))

    iy0 = tl.floor(sy).to(tl.int32)
    ix0 = tl.floor(sx).to(tl.int32)
    iy0 = tl.maximum(tl.minimum(iy0, nH - 1), 0)
    ix0 = tl.maximum(tl.minimum(ix0, nW - 1), 0)
    iy1 = tl.minimum(iy0 + 1, nH - 1)
    ix1 = tl.minimum(ix0 + 1, nW - 1)

    wy = sy - iy0.to(tl.float32)        # [BLK_OH]
    wx = sx - ix0.to(tl.float32)        # [BLK_OW]

    # weights: y-terms per row [BLK_OH,1]; x-terms per col [1,BLK_OW]; outer.
    a00 = (1.0 - wy)[:, None] * (1.0 - wx)[None, :]   # [BLK_OH,BLK_OW]
    a01 = (1.0 - wy)[:, None] * wx[None, :]
    a10 = wy[:, None] * (1.0 - wx)[None, :]
    a11 = wy[:, None] * wx[None, :]

    row0 = iy0.to(tl.int64)[:, None] * nW
    row1 = iy1.to(tl.int64)[:, None] * nW
    col0 = ix0.to(tl.int64)[None, :]
    col1 = ix1.to(tl.int64)[None, :]

    # per-row top/bottom source row offset; per-col left/right source col offset.
    r0 = row0 + tl.zeros((BLK_OH, 1), tl.int64)
    r1 = row1 + tl.zeros((BLK_OH, 1), tl.int64)
    c0 = col0 + tl.zeros((1, BLK_OW), tl.int64)
    c1 = col1 + tl.zeros((1, BLK_OW), tl.int64)

    v00 = tl.load(base + r0 + c0)
    v01 = tl.load(base + r0 + c1)
    v10 = tl.load(base + r1 + c0)
    v11 = tl.load(base + r1 + c1)

    interp = v00 * a00 + v01 * a01 + v10 * a10 + v11 * a11

    res = ((interp > 0.5) & (interp < 1.0)).to(tl.int8)

    orow = (oh.to(tl.int64) * NW)[:, None] + tl.zeros((BLK_OH, 1), tl.int64)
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
        S = float(H) / float(NH)

        x32 = x.contiguous().to(torch.float32)
        out = torch.empty((n, c, NH, NW), dtype=torch.int8, device=x.device)

        BLK_OH = 16
        BLK_OW = 16
        grid = (triton.cdiv(NH, BLK_OH), triton.cdiv(NW, BLK_OW), n * c)
        _bilinear_bool_kernel[grid](
            x32, out, H, W, NH, NW, S,
            BLK_OH=BLK_OH, BLK_OW=BLK_OW, MODE=mode,
        )
        return out.view(torch.bool)
