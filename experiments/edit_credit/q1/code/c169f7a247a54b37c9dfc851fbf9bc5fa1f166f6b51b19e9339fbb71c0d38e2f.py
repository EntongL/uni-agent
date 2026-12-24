import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_d2(
    xP, oP,
    nB, nC, nH, nW,
    Hs, Ws, Ho, Wo, HsWo,
):
    pid = tl.program_id(0)
    qW = pid % nW
    qH = (pid // nW) % nH
    c = (pid // (nW * nH)) % nC
    b = pid // (nW * nH * nC)
    rX0 = qW * 2
    rY0 = qH * 2
    i00x = rX0 + 0
    i10x = rX0 + 1
    i01x = rX0 + 0
    i11x = rX0 + 1
    i00y = rY0 + 0
    i10y = rY0 + 1
    i01y = rY0 + 0
    i11y = rY0 + 1
    m00 = (i00x < Ws) & (i00y < Hs)
    m10 = (i10x < Ws) & (i10y < Hs)
    m01 = (i01x < Ws) & (i01y < Hs)
    m11 = (i11x < Ws) & (i11y < Hs)
    sB = Hs * Ws
    bchW = b * sB + c * sB
    bx0 = bchW + i00y * Ws + i00x
    bx1 = bchW + i10y * Ws + i10x
    bx2 = bchW + i01y * Ws + i01x
    bx3 = bchW + i11y * Ws + i11x
    cx0 = bx0 + sB
    cx1 = bx1 + sB
    cx2 = bx2 + sB
    cx3 = bx3 + sB
    m1 = m00
    m2 = m10
    m3 = m01
    m4 = m11
    y00b = tl.load(xP + bx0, mask=m1, other=0.0).to(tl.float32)
    y10b = tl.load(xP + bx1, mask=m2, other=0.0).to(tl.float32)
    y01b = tl.load(xP + bx2, mask=m3, other=0.0).to(tl.float32)
    y11b = tl.load(xP + bx3, mask=m4, other=0.0).to(tl.float32)
    y00c = tl.load(xP + cx0, mask=m1, other=0.0).to(tl.float32)
    y10c = tl.load(xP + cx1, mask=m2, other=0.0).to(tl.float32)
    y01c = tl.load(xP + cx2, mask=m3, other=0.0).to(tl.float32)
    y11c = tl.load(xP + cx3, mask=m4, other=0.0).to(tl.float32)
    a00 = (y00b + y00c) * 0.5
    a10 = (y10b + y10c) * 0.5
    a01 = (y01b + y01c) * 0.5
    a11 = (y11b + y11c) * 0.5
    top0 = a00 * 1.0 + a01 * 0.0
    top1 = a10 * 1.0 + a11 * 0.0
    fy = (rY0 * 2).to(tl.float32)
    fyv = (2.0 - fy) * 0.0
    top0v = top0 * (1.0 - fyv) + top0 * fyv
    top1v = top1 * (1.0 - fyv) + top1 * fyv
    yv = (top0v + top1v) * 0.5
    oobv = (y00b + y10b + y01b + y11b) < 0.0
    cond = (yv > 0.5) & (yv < 1.0)
    cond = tl.where(oobv, False, cond)
    cond = tl.where(m1, cond, False)
    oob = b * (nC * Ho * Wo) + c * (Ho * Wo) + qH * Wo + qW
    tl.store(oP + oob, cond)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, interpolate_shape, interpolate_mode, interpolate_align_corners):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.interpolate_shape = tuple(interpolate_shape)
        self.interpolate_mode = interpolate_mode
        self.interpolate_align_corners = interpolate_align_corners

    def forward(self, x):
        x32 = x.contiguous().to(torch.float32)
        B, C, Hs, Ws = x32.shape
        Ho = int(self.interpolate_shape[0])
        Wo = int(self.interpolate_shape[1])
        oC = self.out_channels
        assert self.interpolate_mode == "bilinear" and self.interpolate_align_corners is False
        assert Hs == 2 * Ho and Ws == 2 * Wo and C % oC == 0
        R = C // oC
        nC = R * oC
        nH = Ho // 2
        nW = Wo // 2
        outB = torch.empty((B, nC, Ho, Wo), dtype=torch.bool, device=x32.device)
        g0 = B * nC * nH * nW
        _k_d2[(g0,)](x32, outB, B, nC, nH, nW, Hs, Ws, Ho, Wo, Hs * Wo)
        return outB


def _get_inputs():
    return [torch.randn(16, 3, 256, 256)]


def _get_init_inputs():
    return [3, 64, (128, 128), "bilinear", False]
