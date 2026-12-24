import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (ConstantPad2d(padding=(2,2,2,2)) then flip on dims [0,1]):
#   padded = ConstantPad2d((2,2,2,2), value=padding_value)(x)      # (B+4, C+4, H+4, W+4)
#   out    = torch.flip(padded, [0, 1])
#   out[oB,oC,oH,oW] = x[B-1-oB, C-1-oC, oH-2, oW-2]  if oB<B, oC<C, oH in [2,H+2), oW in [2,W+2)
#   out[oB,oC,oH,oW] = padding_value                            otherwise
# with iB = B-1-oB, iC = C-1-oC.
#
# Canonical 1D element-wise mapping for the NPU (Ascend/BiSheng) Triton backend:
# one output element per thread; per-element SCALAR predicates + tl.where (no scalar-mask
# tl.load, no vectorized multi-element tile).  Grid is a plain element-wise arange grid.


@triton.jit
def _pad_flip2d_kernel(
    X,                       # *{float32}, source (B, C, H, W) contiguous
    OUT,                     # *{float32}, dest   (B+4, C+4, H+4, W+4) contiguous
    B, C, H, W,
    PB, PC,                  # output strides for oB, oC (elements)
    SB, SC,                  # source strides for iB, iC (elements)
    PW,                      # W + 4  (output inner extent)
    NHW,                     # (H+4) * (W+4)
    PADVAL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    NELEM = (B + 4) * (C + 4) * NHW
    valid = offs < NELEM

    # linearize oB, oC, oH, oW from the flat index
    oW = offs % PW
    rem = offs // PW
    oH = rem % (H + 4)
    rem = rem // (H + 4)
    oC = rem % (C + 4)
    oB = rem // (C + 4)

    # scalar per-element in-source-plane predicate
    inplane = (oB < B) & (oC < C) & (oH >= 2) & (oH < (H + 2)) & (oW >= 2) & (oW < (W + 2))
    iB = (B - 1) - oB
    iC = (C - 1) - oC
    sh = oH - 2
    sw = oW - 2

    src = X + iB * SB + iC * SC + sh * W + sw
    val = tl.load(src, mask=valid & inplane, other=PADVAL)
    val = tl.where(inplane, val, PADVAL)

    out = OUT + oB * PB + oC * PC + oH * PW + oW
    tl.store(out, val, mask=valid)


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
        PW = W + 4
        nHW = (H + 4) * (W + 4)
        NELEM = (B + 4) * (C + 4) * nHW

        out = torch.empty((B + 4, C + 4, H + 4, W + 4), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(NELEM, BLOCK_SIZE),)

        _pad_flip2d_kernel[grid](
            x, out,
            B, C, H, W,
            PB, PC,
            SB, SC,
            PW,
            nHW,
            self.padding_value,
            BLOCK_SIZE,
        )
        return out
