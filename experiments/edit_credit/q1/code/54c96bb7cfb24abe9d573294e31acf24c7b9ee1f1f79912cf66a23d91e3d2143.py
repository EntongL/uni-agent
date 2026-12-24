import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_full(
    Xptr, Op,
    C, H, C2,
    OI,  # C2 * H : output feature stride per batch row
    total_ij,
    BLOCK_IJ: tl.constexpr,
):
    # Grid: (b, tile_over_ij). Each program handles BLOCK_IJ consecutive (i,j)
    # elements of the C2*H flattened GLU half, for one batch row b.
    b = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)

    offs = tile * BLOCK_IJ + tl.arange(0, BLOCK_IJ).to(tl.int64)
    mask = offs < total_ij

    # offs enumerates (i in [0,C2), j in [0,H)) row-major: i = offs//H, j = offs%H
    i = offs // H
    j = offs % H

    laddr = (b * C + i) * H + j
    raddr = (b * C + i + C2) * H + j

    lv = tl.load(Xptr + laddr, mask=mask)
    rv = tl.load(Xptr + raddr, mask=mask)

    out = tl.sigmoid(lv) * rv

    oaddr = b * OI + offs
    tl.store(Op + oaddr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, C, H = x.shape
        C2 = C // 2
        OI = C2 * H
        x = x.contiguous()

        out = torch.empty((B, OI), device=x.device, dtype=x.dtype)

        total_ij = C2 * H

        # choose largest power-of-two block <= min(4096, total_ij) dividing total_ij
        mm = min(4096, total_ij)
        e = mm.bit_length() - 1
        blk = 1
        for ee in range(e, -1, -1):
            cc = 1 << ee
            if total_ij % cc == 0:
                blk = cc
                break
        BLOCK_IJ = blk

        ntile = total_ij // BLOCK_IJ
        grid = (B, ntile)
        _glu_flatten_full[grid](
            x, out, C, H, C2, OI, total_ij,
            BLOCK_IJ=BLOCK_IJ,
        )
        return out
