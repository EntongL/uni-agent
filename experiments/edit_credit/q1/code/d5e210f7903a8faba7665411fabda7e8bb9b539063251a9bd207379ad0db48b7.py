import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused ConstantPad2d(padding=(2,2,2,2), value=xP) then flip([0,1]) on NCHW.
#   out[b,c,h,w] = X[ xB-1-b, xC-1-c, xH-1-h, xW-1-w ]  (in-range indices)
#                = xP                                     (elsewhere)
# Grid: axis0 = (oB*oC*oH) row programs, axis1 = w-tile programs.  Only scalar
# program_id axes 0 and 1 are used.  All tl.arange bounds are constexpr ints.
@triton.jit
def _padflip_row(X, OUT, xB, xC, xH, xW, oB, oC, oH, oW, xP, BLK_W):
    pid = tl.program_id(0)            # one row (b,c,h)
    pidw = tl.program_id(1)           # w-tile
    oH2 = oH * oW
    oC2 = oC * oH2
    t = pid % oH
    u = (pid // oH) % oC
    v = pid // (oH * oC)
    b_src = (oB - 1) - v
    c_src = (oC - 1) - u
    h_src = (oH - 1) - t
    sb = b_src * (xC * xH * xW) + c_src * (xH * xW) + h_src * xW
    baseOK = (b_src >= 0) & (c_src >= 0) & (c_src < xC) & (h_src >= 0) & (h_src < xH)
    out_base = v * oC2 + u * oH2 + t * oW
    w = pidw * BLK_W + tl.arange(0, BLK_W)
    m = w < oW
    w_src = (oW - 1) - w
    inAll = baseOK & (w_src >= 0) & (w_src < xW)
    val = tl.load(X + sb + w_src, mask=inAll, other=xP)
    tl.store(OUT + out_base + w, val, mask=m)


def _launch_padflip(x, xP):
    xB, xC, xH, xW = x.shape
    oB, oC, oH, oW = xB + 4, xC + 4, xH + 4, xW + 4
    oWi = int(oW)
    BLK_W = 1
    while (BLK_W * 2) <= oWi and (BLK_W * 2) <= 1024:
        BLK_W *= 2
    out = torch.empty((oB, oC, oH, oW), dtype=x.dtype, device=x.device)
    grid = (oB * oC * oH, triton.cdiv(oW, BLK_W))
    _padflip_row[grid](x, out, xB, xC, xH, xW, oB, oC, oH, oW, xP, BLK_W)
    return out


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.xP = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _launch_padflip(x, self.xP)
