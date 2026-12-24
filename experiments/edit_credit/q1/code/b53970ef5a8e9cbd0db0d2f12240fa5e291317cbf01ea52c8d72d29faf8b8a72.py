import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_fwd(
    X, W, CB, SB, OUT,
    Cin, Cout, kH, kW, H, Wd, Ho, Wo, Bsz,
    offset, d2r,
    BO: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
):
    pid_o = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)
    pid_b = tl.program_id(3)

    orow = pid_o * BO + tl.arange(0, BO)
    hrow = pid_h * BH + tl.arange(0, BH)
    wcol = pid_w * BW + tl.arange(0, BW)

    o_mask = orow < Cout
    h_mask = hrow < Ho
    w_mask = wcol < Wo

    acc = tl.zeros((BO, BH, BW), dtype=tl.float32)

    for ic in tl.static_range(Cin):
        for kh in tl.static_range(kH):
            for kw in tl.static_range(kW):
                ii = hrow + kh
                jj = wcol + kw
                triu = (jj[None, :] >= (ii[:, None] + offset))
                inb = (ii[:, None] >= 0) & (ii[:, None] < H) & (jj[None, :] >= 0) & (jj[None, :] < Wd)
                m2 = triu & inb
                hwb = (h_mask[:, None] & w_mask[None, :])
                xbase = ((pid_b * Cin + ic) * H) * Wd
                xv = tl.load(X + xbase + ii[:, None] * Wd + jj[None, :], mask=hwb & m2, other=0.0)
                xv = (xv * d2r).to(tl.float32)
                wv = tl.load(W + (orow[:, None] * Cin + ic) * (kH * kW) + kh * kW + kw, mask=o_mask[:, None], other=0.0)
                acc += wv[:, None, None] * xv[None, :, :]

    cbv = tl.load(CB + orow, mask=o_mask, other=0.0)
    sbv = tl.load(SB + orow, mask=o_mask, other=0.0)
    acc += (cbv + sbv)[:, None, None]

    obase = (pid_b * Cout + orow)[:, None, None] * Ho
    hoff = hrow[None, :, None]
    woff = wcol[None, None, :]
    out_off = (obase + hoff) * Wo + woff
    omask = (o_mask[:, None, None] & h_mask[None, :, None]) & w_mask[None, None, :]
    tl.store(OUT + out_off, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, offset=0):
        super().__init__()
        self.triu = torch.triu
        self.deg2rad = torch.deg2rad
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.offset = offset

    def forward(self, x):
        Bsz, Cin, H, Wd = x.shape
        Cout = self.conv2d.out_channels
        kH = self.conv2d.kernel_size[0]
        kW = self.conv2d.kernel_size[1]
        Ho = H - kH + 1
        Wo = Wd - kW + 1
        out = torch.empty((Bsz, Cout, Ho, Wo), device=x.device, dtype=x.dtype)
        Wt = self.conv2d.weight.data
        CB = self.conv2d.bias.data
        SB = self.bias.data.reshape(Cout)
        d2r = float(math.pi) / 180.0
        BO, BH, BW = 8, 32, 32
        grid = (triton.cdiv(Cout, BO), triton.cdiv(Ho, BH), triton.cdiv(Wo, BW), Bsz)
        _conv2d_fwd[grid](
            x, Wt, CB, SB, out,
            Cin, Cout, kH, kW, H, Wd, Ho, Wo, Bsz,
            self.offset, d2r,
            BO=BO, BH=BH, BW=BW,
        )
        return out
