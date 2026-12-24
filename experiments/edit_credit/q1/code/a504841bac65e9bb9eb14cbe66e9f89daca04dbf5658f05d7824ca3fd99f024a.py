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
#   = x[B-1-oB, C-1-oC, oH-2, oW-2]   when oH in [2,H+2) and oW in [2,W+2) and (oB,oC) in [0,B)x[0,C)
#   = padding_value                    otherwise
# with iB = B-1-oB, iC = C-1-oC  (iB in [0,B) iff oB in [0,B); likewise for C).
#
# Grid: fixed 256 programs.  Each program strides over the (oB, oC) pairs and, for each,
# tiles the dense 2D H x W plane with constexpr tile dims (no wasted lanes; only the two
# per-tile boundary masks guard the last tile).


@triton.jit
def _pad_flip2d_kernel(
    X,                       # *{float32}, source shape (B, C, H, W) contiguous
    OUT,                     # *{float32}, dest shape (B+4, C+4, H+4, W+4) contiguous
    B, C, H, W,
    PB, PC,                  # output strides for oB, oC (elements)
    SB, SC,                  # source strides for iB, iC (elements)
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
    PW,                      # W + 4  (output inner extent)
    PADVAL,
):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)

    offs_h = tl.arange(0, TILE_H)
    offs_w = tl.arange(0, TILE_W)

    # Each program strides over all (oB, oC) pairs; the dense H x W plane is covered by a
    # single 2D tile per pair (padded H x W is small enough to tile in one 32x32 tile).
    for it in range(pid, B * C, NPROG):
        oC = it % C
        oB = it // C

        iB = (B - 1) - oB
        iC = (C - 1) - oC
        valid_bc = (oB < B) & (oC < C)

        oh = offs_h
        ow = offs_w

        in_h = (oh >= 2) & (oh < (H + 2))
        in_w = (ow >= 2) & (ow < (W + 2))
        inplane = in_h & in_w

        sh = tl.where(in_h, oh - 2, 0)
        sw = tl.where(in_w, ow - 2, 0)

        src = X + iB * SB + iC * SC + sh[:, None] * W + sw[None, :]

        safe = valid_bc & inplane
        load_mask = safe & (oh[:, None] < (H + 4)) & (ow[None, :] < (W + 4))
        val = tl.load(src, mask=load_mask, other=PADVAL)

        out = OUT + oB * PB + oC * PC + oh[:, None] * PW + ow[None, :]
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
        PW = W + 4

        out = torch.empty((B + 4, C + 4, H + 4, W + 4), device=x.device, dtype=x.dtype)

        # Constexpr tile dims: must be power-of-two and at least the padded H/W extents.
        def _p2(n):
            p = 1
            while p < n:
                p *= 2
            return p

        TILE_H = _p2(H + 4)
        TILE_W = _p2(W + 4)

        _pad_flip2d_kernel[(256,)](
            x, out,
            B, C, H, W,
            PB, PC,
            SB, SC,
            TILE_H, TILE_W,
            PW,
            self.padding_value,
        )
        return out
