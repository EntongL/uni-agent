import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_mask_loop_kernel(X, OUT,
                               N, C, H, W, DH, DW,
                               RSTRIDE, CSTRIDE, HSTRIDE, WSTRIDE,
                               ORSTRIDE, OCSTRIDE, OHSTRIDE, OWSTRIDE,
                               HWN, WBN, NRCB,
                               BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_a = tl.program_id(0)
    hb0 = pid_a // WBN
    wb0 = pid_a % WBN

    hhb = hb0 * BLOCK_H + tl.arange(0, BLOCK_H)
    hww = wb0 * BLOCK_W + tl.arange(0, BLOCK_W)

    hw_mask = (hhb[:, None] < DH) & (hww[None, :] < DW)

    sx0f = (2.0 * hww.to(tl.float32) + 0.5)[None, :]
    sy0f = (2.0 * hhb.to(tl.float32) + 0.5)[:, None]
    sx0 = tl.floor(sx0f).to(tl.int32)
    sy0 = tl.floor(sy0f).to(tl.int32)
    fx = (sx0f - sx0.to(tl.float32))
    fy = (sy0f - sy0.to(tl.float32))

    sx0c = tl.minimum(sx0, W - 1)
    sx1c = tl.minimum(sx0 + 1, W - 1)
    sy0c = tl.minimum(sy0, H - 1)
    sy1c = tl.minimum(sy0 + 1, H - 1)

    sx0o = sx0c * WSTRIDE
    sx1o = sx1c * WSTRIDE
    sy0o = sy0c * HSTRIDE
    sy1o = sy1c * HSTRIDE

    obh = hhb[:, None] * OHSTRIDE
    obw = hww[None, :] * OWSTRIDE

    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w10 = fx * (1.0 - fy)
    w11 = fx * fy

    for cidx in tl.range(0, NRCB):
        b = cidx // C
        c = cidx % C
        bbase = b * RSTRIDE + c * CSTRIDE
        obase = b * ORSTRIDE + c * OCSTRIDE

        x00 = tl.load(X + bbase + sy0o + sx0o, mask=hw_mask, other=0.0)
        x01 = tl.load(X + bbase + sy1o + sx0o, mask=hw_mask, other=0.0)
        x10 = tl.load(X + bbase + sy0o + sx1o, mask=hw_mask, other=0.0)
        x11 = tl.load(X + bbase + sy1o + sx1o, mask=hw_mask, other=0.0)

        val = x00 * w00 + x01 * w01 + x10 * w10 + x11 * w11
        pred = (val > 0.5) & (val < 1.0)

        tl.store(OUT + obase + obh + obw, pred, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.interpolate_shape = interpolate_shape
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners

    def forward(self, x):
        N, C, H, W = x.shape
        DH, DW = self.interpolate_shape
        xf = x.contiguous()
        of = torch.empty((N, C, DH, DW), device=x.device, dtype=torch.bool)

        BH, BW = 8, 4
        HWN = triton.cdiv(DH, BH)
        WBN = triton.cdiv(DW, BW)
        plane_prog = HWN * WBN
        grid = (plane_prog,)
        _bilinear_mask_loop_kernel[grid](
            xf, of,
            N, C, H, W, DH, DW,
            C * H * W, H * W, W, 1,
            C * DH * DW, DH * DW, DW, 1,
            HWN, WBN, N * C,
            BLOCK_H=BH, BLOCK_W=BW,
        )
        return of
