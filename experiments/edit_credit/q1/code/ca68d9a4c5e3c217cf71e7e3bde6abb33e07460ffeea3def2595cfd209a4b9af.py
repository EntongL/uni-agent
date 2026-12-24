import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConstantPad2d(padding=(2,2,2,2), value=PV) then torch.flip(x, [0, 1]).
# For shape (B, C, H, W): flip on dim0 -> output batch i comes from source
# batch (OB-1-i); dim1 (C) flip is identity here.  Result:
#   out[i, j, h, w] = x[OB-1-i, j, h-2, w-2]  for 2<=h<H+2 and 2<=w<W+2
#   out[i, j, h, w] = PV                       otherwise
#
# Layout: each program owns a (i, j, w) column and loops over a contiguous
# h-tile.  X[sb, j, h-2, w] and OUT[i, j, h, w] are both contiguous along h,
# so the inner load/store are plain contiguous vectors (no masked gathers).
# w spans the full OW (interior + L/R boundary columns); the 4 boundary rows
# and 8 corners are handled separately.


@triton.jit
def _fill_kernel(
    X, OUT,
    B, C, H, W,
    OB, OC, OH, OW,
    PV,
    BLOCK_H: tl.constexpr,
):
    ij = tl.program_id(0)
    w = tl.program_id(1)
    hpid = tl.program_id(2)
    NT = tl.cdiv(H, BLOCK_H)
    nprog = tl.num_programs(0)

    i = ij // C
    j = ij % C
    sb = OB - 1 - i
    xb = X + ((sb * C + j) * H + 0) * W + w
    ob = OUT + ((i * OC + j) * OH + 2) * OW + w

    t = hpid
    while t < NT:
        offs = t * BLOCK_H + tl.arange(0, BLOCK_H)
        v = tl.load(xb + offs * W)
        tl.store(ob + offs * OW, v)
        t += nprog


@triton.jit
def _corner_kernel(
    X, OUT,
    B, C, H, W,
    OB, OC, OH, OW,
    PV,
):
    ij = tl.program_id(0)
    k = tl.program_id(1)

    i = ij // C
    j = ij % C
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
        PV = self.padding_value

        out = torch.empty((OB, OC, OH, OW), dtype=x.dtype, device=x.device)
        # PV fills the 4 boundary rows and the L/R boundary columns of the
        # interior rows (those columns are untouched by _fill_kernel).
        out.fill_(PV)

        BH = 32
        _fill_kernel[(OB * OC, OW, triton.cdiv(H, BH))](
            x, out, B, C, H, W, OB, OC, OH, OW, PV, BLOCK_H=BH)
        _corner_kernel[(OB * OC, 8)](
            x, out, B, C, H, W, OB, OC, OH, OW, PV)
        return out
