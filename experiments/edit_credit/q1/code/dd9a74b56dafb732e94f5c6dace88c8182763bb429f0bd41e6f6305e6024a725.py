import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# AdaptiveAvgPool2d(out_spatial) then sigmoid.
#
# nn.AdaptiveAvgPool2d with a scalar output size pools each output spatial
# index o over the floor-defined input region:
#       start = floor(o  * in / out)
#       end   = floor((o+1) * in / out)
#       pooled[o] = mean( x[..., start:end, ...] )
#
# Implemented exactly with a Triton reduction.  One program handles a square
# tile of output cells for a fixed (batch, channel); each cell reduces over its
# own (possibly ragged) input region via masked gathers, so any in/out ratio is
# supported.  A final sigmoid is fused into the store.
# ---------------------------------------------------------------------------


@triton.jit
def _adaptive_avgpool_sigmoid_kernel(
    x_ptr,             # *f32 [B, C, H, W] contiguous
    out_ptr,           # *f32 [B, C, OH, OW] contiguous
    B, C, H, W,        # input dims
    OH, OW,            # output spatial dims
    X_PLANE,           # elems per (b,c) input plane  = H * W
    OUT_PLANE,         # elems per (b,c) output plane = OH * OW
    HROW_STRIDE,       # X row stride = W
    ORow_STRIDE,       # OUT row stride = OW
    TOUT: tl.constexpr,    # output tile edge (square TOUT x TOUT per program)
    RH_MAX: tl.constexpr,  # max rows in any single input region (loop bound)
    RW_MAX: tl.constexpr,  # max cols in any single input region
):
    pid_bc = tl.program_id(0)          # over B * C
    pid_oh = tl.program_id(1)          # tile index over OH
    pid_ow = tl.program_id(2)          # tile index over OW

    b = pid_bc // C
    c = pid_bc % C

    # contiguous planes: x[b,c,:,:] starts at b*C*H*W + c*H*W ; out at b*C*OH*OW + c*OH*OW
    x_plane = x_ptr + (b * C + c) * H * W
    out_plane = out_ptr + (b * C + c) * OUT_PLANE

    lane = tl.arange(0, TOUT)
    oh = pid_oh * TOUT + lane          # global output row per lane-row
    ow = pid_ow * TOUT + lane          # global output col per lane-col

    # floor region edges (per row / per col)
    hs = (oh * H) // OH
    he = ((oh + 1) * H) // OH
    ws = (ow * W) // OW
    we = ((ow + 1) * W) // OW

    rlen = (he - hs)                   # [TOUT]
    wlen = (we - ws)                   # [TOUT]

    acc = tl.zeros((TOUT, TOUT), dtype=tl.float32)

    # gather every in-region element for every output cell in the tile.
    for rh in tl.range(0, RH_MAX):
        hrow = hs + rh                                  # [TOUT] rows
        row_ok = (rh < rlen)[:, None]                   # [TOUT,1]
        hbase = x_plane + hrow[:, None] * HROW_STRIDE   # [TOUT,1]
        for rw in tl.range(0, RW_MAX):
            wcol = ws + rw                              # [TOUT] cols
            col_ok = (rw < wlen)[None, :]               # [1,TOUT]
            ok = row_ok & col_ok
            src = hbase + wcol[None, :]
            acc += tl.load(src, mask=ok, other=0.0)

    cnt = (rlen[:, None] * wlen[None, :]).to(tl.float32)  # [TOUT,TOUT]
    pooled = acc / cnt
    sig = tl.sigmoid(pooled)

    dst = out_plane + oh[:, None] * ORow_STRIDE + ow[None, :]
    dst_ok = (oh < OH)[:, None] & (ow < OW)[None, :]
    tl.store(dst, sig, mask=dst_ok)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # out_features == adaptive-pool scalar spatial output size.
        self.out_spatial = out_features

    def forward(self, x):
        B, C, H, W = x.shape
        OH = int(self.out_spatial)
        OW = int(self.out_spatial)

        x = x.contiguous()
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        # per-cell region sizes are bounded by floor-ratio; use a tight bound.
        # For index o, region len = floor((o+1)*in/out) - floor(o*in/out) <= ceil(in/out).
        def _max_region(in_sz, out_sz):
            if out_sz <= 0:
                return 1
            # exact max over o of the floor difference
            best = 0
            for o in range(out_sz):
                ln = ((o + 1) * in_sz) // out_sz - (o * in_sz) // out_sz
                if ln > best:
                    best = ln
            return max(best, 1)

        RH_MAX = _max_region(H, OH)
        RW_MAX = _max_region(W, OW)

        # choose a square output tile edge; keep small region-gather work/program.
        TOUT = 8

        grid = (
            B * C,
            triton.cdiv(OH, TOUT),
            triton.cdiv(OW, TOUT),
        )

        _adaptive_avgpool_sigmoid_kernel[grid](
            x, out,
            B, C, H, W,
            OH, OW,
            H * W, OW * OW, W, OW,
            TOUT=TOUT,
            RH_MAX=RH_MAX,
            RW_MAX=RW_MAX,
        )
        return out
