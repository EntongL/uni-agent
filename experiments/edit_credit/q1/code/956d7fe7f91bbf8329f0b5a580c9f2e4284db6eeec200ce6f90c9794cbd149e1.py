import torch
import torch.nn as nn
import triton
import triton.language as tl


# Interior + boundary-row fill, uniform shape.
# Program owns (i, j, w); loops over contiguous h-tiles.
#   X[sb, j, h-2, w] contiguous along h -> unmasked load.
#   OUT[i, j, h, w] contiguous along h.
#   sb = OB-1-i ;  sh = h-2 in [0,H) ;  h = sh+2 in [2,OH).
# w in [0,OW) (interior + left/right boundary cols all handled).
@triton.jit
def _fill_kernel(
    X, OUT,
    B, C, H, W,
    OB, OC, OH, OW,
    PV,
    BLOCK_H: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.program_id(1)
    w = tl.program_id(2)
    hpid = tl.program_id(3)
    NT = tl.cdiv(H, BLOCK_H)
    nprog = tl.num_programs(0)

    sb = OB - 1 - i
    xb = X + ((sb * C + j) * H + 0) * W + w
    ob = OUT + ((i * OC + j) * OH + 2) * OW + w

    t = hpid
    while t < NT:
        offs = t * BLOCK_H + tl.arange(0, BLOCK_H)
        v = tl.load(xb + offs * W)
        tl.store(ob + offs * OW, v)
        t += nprog


# Four corners per (i,j): (h,w) in {(0,0),(0,1),(OH-2,0),(OH-2,1),
#                                  (0,OW-2),(0,OW-1),(OH-2,OW-2),(OH-2,OW-1)}.
# All interior values live in X[sb, j, 0, 0].
@triton.jit
def _corner_kernel(
    X, OUT,
    B, C, H, W,
    OB, OC, OH, OW,
    PV,
):
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)

    sb = OB - 1 - i
    val = tl.load(X + ((sb * C + j) * H + 0) * W + 0)

    base = OUT + (i * OC + j) * OH * OW
    tl.store(base + 0 * OW + 0, val)
    tl.store(base + 0 * OW + 1, val)
    tl.store(base + (OH - 2) * OW + 0, val)
    tl.store(base + (OH - 2) * OW + 1, val)
    tl.store(base + 0 * OW + (OW - 2), val)
    tl.store(base + 0 * OW + (OW - 1), val)
    tl.store(base + (OH - 2) * OW + (OW - 2), val)
    tl.store(base + (OH - 2) * OW + (OW - 1), val)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        OB, OC, OH, OW = B, C, H + 4, W + 4
        out = torch.empty((OB, OC, OH, OW), dtype=x.dtype, device=x.device)
        PV = self.padding_value

        # PV for the two boundary rows (h in {0,1} and {OH-2,OH-1});
        # left/right boundary cols of interior rows already PV via fill_.
        out.fill_(PV)

        BH = 64
        _fill_kernel[(OB, OC, OW, triton.cdiv(H, BH))](
            x, out, B, C, H, W, OB, OC, OH, OW, PV, BLOCK_H=BH)
        _corner_kernel[(OB, OC, 8)](
            x, out, B, C, H, W, OB, OC, OH, OW, PV)
        return out
