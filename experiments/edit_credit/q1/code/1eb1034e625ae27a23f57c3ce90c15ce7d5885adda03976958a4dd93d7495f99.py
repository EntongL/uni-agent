import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(Xp, Op,
                        B, C, H, W,
                        CBLK: tl.constexpr,
                        WBLK: tl.constexpr):
    bh = tl.program_id(0)        # b * H + h
    cg = tl.program_id(1)        # channel group index
    b = bh // H
    h = bh % H

    cbase = cg * CBLK
    offc = cbase + tl.arange(0, CBLK)
    cmask = offc < C
    offs = tl.arange(0, WBLK)

    # base offset for channel cbase at (b,h) row, column 0
    rowoff = b * (C * H * W) + cbase * (H * W) + h * W
    xp0 = Xp + rowoff
    op0 = Op + b * (H * W) + h * W

    pi = tl.constexpr(3.141592653589793)

    for _ in range(0, W, WBLK):
        smask = offs < W
        colmask = cmask[:, None] & smask[None, :]

        # v[c, w] in fp32
        v = tl.load(xp0 + offc[:, None] * (H * W) + offs[None, :],
                    mask=colmask, other=float("-inf"))

        # argmax over channel axis (axis 0); first-max rule via index tie-break
        m = tl.max(v, 0)                                   # [WBLK]
        eq = (v == m[None, :]) & cmask[:, None]            # [CBLK, WBLK]
        idx = tl.where(eq, offc[:, None], C)               # [CBLK, WBLK]
        am = tl.min(idx, 0)                                # [WBLK] int32

        # sinc(k)=sin(pi*k)/(pi*k), sinc(0)=1; where picks finite lanes only
        kk = am.to(tl.float32)
        ang = kk * pi
        num = tl.sin(ang)
        den = tl.where(kk == 0.0, 1.0, ang)
        sinc = tl.where(kk == 0.0, 1.0, num / den)

        tl.store(op0 + offs, sinc, mask=smask)

        xp0 += WBLK
        op0 += WBLK


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        CBLK = triton.next_power_of_2(max(1, C))
        cg = triton.cdiv(C, CBLK)
        WBLK = 64
        grid = (B * H, cg)
        _argmax_sinc_kernel[grid](x, out, B, C, H, W, CBLK=CBLK, WBLK=WBLK)
        return out
