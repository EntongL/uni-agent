import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused ConstantPad2d(padding=(2,2,2,2), value=xP) then flip([0,1]) on NCHW.
#   out[b,c,h,w] = X[ xB-1-b, xC-1-c, xH-1-h, xW-1-w ]  (in-range indices)
#                = xP                                     (elsewhere)
# Grid axis0 = one program per output row (b,c,h); axis1 = tile id.  The per-tile
# index vector is the bare tl.arange(0, BLK_W) form (the one that compiles in this
# Triton); the tile offset is folded into the *pointer* base, not the arange.
# BLK_W is a compile-time constexpr argument.  A single Triton kernel does the work.
@triton.jit
def _padflip_row(X, OUT, xB, xC, xH, xW, oB, oC, oH, oW, xP, BLK_W: tl.constexpr):
    pid = tl.program_id(0)
    pidw = tl.program_id(1)
    t = pid % oH
    u = (pid // oH) % oC
    v = pid // (oH * oC)
    b_src = (oB - 1) - v
    c_src = (oC - 1) - u
    h_src = (oH - 1) - t
    sb = b_src * (xC * xH * xW) + c_src * (xH * xW) + h_src * xW
    baseOK = (b_src >= 0) & (c_src >= 0) & (c_src < xC) & (h_src >= 0) & (h_src < xH)
    out_base = v * (oC * oH * oW) + u * (oH * oW) + t * oW
    w0 = pidw * BLK_W

    w = tl.arange(0, BLK_W)
    mw = (w + w0) < oW
    src = (oW - 1) - (w + w0)
    inAll = baseOK & (src >= 0) & (src < xW)
    val = tl.load(X + sb + src, mask=inAll, other=xP)
    tl.store(OUT + out_base + w0 + w, val, mask=mw)


def _launch_padflip(x, xP):
    xB, xC, xH, xW = x.shape
    oB, oC, oH, oW = xB + 4, xC + 4, xH + 4, xW + 4
    out = torch.empty((oB, oC, oH, oW), dtype=x.dtype, device=x.device)
    BLK_W = 32
    while BLK_W * 2 <= oW:
        BLK_W *= 2
    tiles = (oW + BLK_W - 1) // BLK_W
    grid = (oB * oC * oH, tiles)
    _padflip_row[grid](x, out, xB, xC, xH, xW, oB, oC, oH, oW, xP, BLK_W)
    return out


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.xP = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _launch_padflip(x, self.xP)
