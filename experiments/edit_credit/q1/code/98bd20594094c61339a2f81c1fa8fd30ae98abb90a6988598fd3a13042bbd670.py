import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   x = ConstantPad2d(padding=(2,2,2,2), value=padding_value)(x)   # pad L/R/T/B by 2
#   x = torch.flip(x, [0, 1])                                      # flip batch and channel dims
#
# Padded shape: (B+4, C+4, H+4, W+4).  After flipping dims 0 and 1:
#   out[oB, oC, oH, oW] = padded[B+3-oB, C+3-oC, oH, oW]
#   = x[B-1-oB, C-1-oC, oH-2, oW-2]     when oH in [2,H+2) and oW in [2,W+2) and (oB,oC) in [0,B)x[0,C)
#   = padding_value                     otherwise
#
# with iB = B-1-oB, iC = C-1-oC (iB in [0,B) iff oB in [0,B); likewise for C).
#
# Grid: fixed 256 programs.  Each program strides over the (oB, oC, tileH, tileW) work
# items; the dense 2D H x W plane is tiled with no wasted lanes.


@triton.jit
def _pad_flip2d_kernel(
    X,                       # *{float32}, source shape (B, C, H, W) contiguous
    OUT,                     # *{float32}, dest shape (B+4, C+4, H+4, W+4) contiguous
    B, C, H, W,
    PB, PC,                  # output strides for oB, oC (elements)
    SB, SC,                  # source strides for iB, iC (elements)
    TILE_H, TILE_W,
    TW, TH,                  # (W+4)//TILE_W, (H+4)//TILE_H  (ceil)
    PADVAL,
):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)

    offs_h = tl.arange(0, TILE_H)
    offs_w = tl.arange(0, TILE_W)

    # Total (oB, oC, tileH, tileW) work items; each program strides over them.
    TOTAL = B * C * TH * TW
    for it in range(pid, TOTAL, NPROG):
        # decomposition: it = (((oB * C) + oC) * TH + tH) * TW + tW
        tW = it % TW
        rem = it // TW
        tH = rem % TH
        rem = rem // TH
        oC = rem % C
        oB = rem // C

        iB = (B - 1) - oB
        iC = (C - 1) - oC
        valid_bc = (oB < B) & (oC < C)

        oh = tH * TILE_H + offs_h
        ow = tW * TILE_W + offs_w

        in_h = (oh >= 2) & (oh < (H + 2))
        in_w = (ow >= 2) & (ow < (W + 2))
        inplane = in_h & in_w

        sh = tl.where(in_h, oh - 2, 0)
        sw = tl.where(in_w, ow - 2, 0)

        src = X + iB * SB + iC * SC + sh[:, None] * W + sw[None, :]

        safe = valid_bc & inplane
        mask = safe & (oh[:, None] < (H + 4)) & (ow[None, :] < (W + 4))
        val = tl.load(src, mask=mask, other=PADVAL)

        out = OUT + oB * PB + oC * PC + oh[:, None] * (W + 4) + ow[None, :]
        tl.store(out, val, mask=(oh[:, None] < (H + 4)) & (ow[None, :] < (W + 4)))


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape

        PB = (C + 4) * (H + 4) * (W + 4)
        PC = (H + 4) * (W + 4)
        SB = C * H * W
        SC = H * W

        out = torch.empty((B + 4, C + 4, H + 4, W + 4), device=x.device, dtype=x.dtype)

        TILE_H = 32
        TILE_W = 32
        tw = triton.cdiv(W + 4, TILE_W)
        th = triton.cdiv(H + 4, TILE_H)

        _pad_flip2d_kernel[(256,)](
            x, out,
            B, C, H, W,
            PB, PC,
            SB, SC,
            TILE_H, TILE_W,
            tw, th,
            self.padding_value,
        )
        return out
