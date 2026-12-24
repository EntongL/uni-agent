import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_eq_tile2d_kernel(
    X, OUT,
    H, W, OH, OW,
    rH, rW,
    W32, OW32, HW32,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    # per-(n,c) plane base as int64 scalar; intra-plane offsets kept int32
    plane = pid_nc.to(tl.int64) * HW32
    xbase = X + plane
    obase = OUT + pid_nc.to(tl.int64) * (OH * OW)

    oh0 = pid_oh * BLOCK_H
    ow0 = pid_ow * BLOCK_W
    ohv = oh0 + tl.arange(0, BLOCK_H)
    owv = ow0 + tl.arange(0, BLOCK_W)
    mrow = ohv < OH
    mcol = owv < OW
    mask = mrow[:, None] & mcol[None, :]

    # vertical sampling constants (1D over rows)
    src_h = (ohv + 0.5).to(tl.float32) * rH - 0.5
    h0f = tl.floor(src_h)
    h0i = h0f.to(tl.int32)
    h1i = h0i + 1
    h0c = tl.maximum(tl.minimum(h0i, H - 1), 0)
    h1c = tl.maximum(tl.minimum(h1i, H - 1), 0)
    wh = (src_h - h0f).to(tl.float32)
    wh0 = 1.0 - wh

    # horizontal sampling constants (1D over cols)
    src_w = (owv + 0.5).to(tl.float32) * rW - 0.5
    w0f = tl.floor(src_w)
    w0i = w0f.to(tl.int32)
    w1i = w0i + 1
    w0c = tl.maximum(tl.minimum(w0i, W - 1), 0)
    w1c = tl.maximum(tl.minimum(w1i, W - 1), 0)
    ww = (src_w - w0f).to(tl.float32)
    ww0 = 1.0 - ww

    # int32 2D intra-plane offsets
    r0 = h0c.to(tl.int32) * W32
    r1 = h1c.to(tl.int32) * W32
    c0 = w0c.to(tl.int32)
    c1 = w1c.to(tl.int32)

    o00 = r0[:, None] + c0[None, :]
    o01 = r0[:, None] + c1[None, :]
    o10 = r1[:, None] + c0[None, :]
    o11 = r1[:, None] + c1[None, :]

    a00 = tl.load(xbase + o00, mask=mask, other=0.0)
    a01 = tl.load(xbase + o01, mask=mask, other=0.0)
    a10 = tl.load(xbase + o10, mask=mask, other=0.0)
    a11 = tl.load(xbase + o11, mask=mask, other=0.0)

    top = a00 * ww0[None, :] + a01 * ww[None, :]
    bot = a10 * ww0[None, :] + a11 * ww[None, :]
    val = top * wh0[:, None] + bot * wh[:, None]

    eq = (val == val) & (val == val)

    orow = ohv.to(tl.int32) * OW32
    ocol = owv.to(tl.int32)
    ooff = orow[:, None] + ocol[None, :]
    tl.store(obase + ooff, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        sf = self.scale_factor
        OH = int(round(H * sf))
        OW = int(round(W * sf))
        NC = N * C

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.bool)
        if OH <= 0 or OW <= 0:
            return out

        rH = (H - 1) / (OH - 1) if OH > 1 else 0.0
        rW = (W - 1) / (OW - 1) if OW > 1 else 0.0

        BLOCK_H = 8
        BLOCK_W = 64
        ohb = triton.cdiv(OH, BLOCK_H)
        owb = triton.cdiv(OW, BLOCK_W)
        grid = (NC, ohb, owb)
        _bilinear_eq_tile2d_kernel[grid](
            x, out, H, W, OH, OW, rH, rW,
            W, OW, H * W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
