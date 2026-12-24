import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConstantPad2d(padding=(2,2,2,2), value=PV) then flip([0,1]).
# pad (l=2, r=2, t=2, b=2); flip dims 0(N) and 1(C) only.
# out[n, c, oh, ow] = pad2d[n, c, oh-2, ow-2] = x[nb-1-n, nc-1-c, oh-2, ow-2]
#   when (oh-2, ow-2) inside (NH, NW), else PV.
@triton.jit
def _pad2d_flip_kernel(
    x_ptr, o_ptr,
    NH, NW,
    xnb, xnc, xnh, xnw,
    onb, onc, onh, onw,
    PTL, PTT,
    PV,
    BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    oh0 = tl.program_id(1) * BLOCK_H
    ow0 = tl.program_id(2) * BLOCK_W

    rc = tl.arange(0, BLOCK_C)
    rh = tl.arange(0, BLOCK_H)
    rw = tl.arange(0, BLOCK_W)
    oh = oh0 + rh
    ow = ow0 + rw

    sh = oh - PTT
    sw = ow - PTL
    ok2 = (sh >= 0) & (sh < NH) & (sw >= 0) & (sw < NW)
    ok3 = tl.broadcast_to(ok2[None, :, :], (BLOCK_C, BLOCK_H, BLOCK_W))

    xoff = (NB1N - n) * xnb + (NC1C - rc[:, None, None]) * xnc \
        + sh[None, :, None] * xnh + sw[None, None, :] * xnw
    vals = tl.load(x_ptr + xoff, mask=ok3, other=PV)

    ooff = n * onb + rc[:, None, None] * onc + oh[None, :, None] * onh + ow[None, None, :] * onw
    tl.store(o_ptr + ooff, vals)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        NB, NC, NH, NW = x.shape
        PTL, PBR, PTT, PBL = 2, 2, 2, 2
        OH = NH + PTT + PBL
        OW = NW + PTL + PBR
        o = torch.empty((NB, NC, OH, OW), device=x.device, dtype=x.dtype)

        BC, BH, BW = 4, 32, 32
        grid = (NB, triton.cdiv(OH, BH), triton.cdiv(OW, BW))
        _pad2d_flip_kernel[grid](
            x, o, NH, NW,
            NC * NH * NW, NH * NW, NW, 1,
            NC * OH * OW, OH * OW, OW, 1,
            PTL, PTT,
            self.pv,
            BLOCK_C=BC, BLOCK_H=BH, BLOCK_W=BW,
        )
        return o
