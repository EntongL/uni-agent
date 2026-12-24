import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference op:  x = ReLU6( F.cosine_similarity(x1, x2) )
#   F.cosine_similarity defaults to dim=1 (reduce over the channel dim, size C), eps=1e-8.
#   Inputs contiguous (B, C, H, W) float32.  Output shape (B, H, W).
#
#   out[b,h,w] = clamp( S12 / ( sqrt(S11) * sqrt(S22) + eps ), 0, 6 )
#     S12 = sum_c x1[b,c,h,w] * x2[b,c,h,w]
#     S11 = sum_c x1[b,c,h,w]^2
#     S22 = sum_c x2[b,c,h,w]^2
#
# Memory layout note: x1[b,c,h,w] lives at flat  (b*C + c)*HW + h*W + w,  HW = H*W.
# For a fixed (b,h) row and a contiguous block of w, each channel c is a *contiguous*
# vector -> fully coalesced loads.  We grid over (row = b*H+h, w-block) and loop c.


@triton.jit
def _cosre6_coalesced(X1, X2, OUT,
                      H, W, C,
                      eps,
                      BLOCK_W: tl.constexpr):
    r = tl.program_id(0)          # row index over B*H  (b-major: b = r//H, h = r%H)
    wb = tl.program_id(1)         # w-block index

    b = r // H
    h = r % H

    w0 = wb * BLOCK_W
    woffs = w0 + tl.arange(0, BLOCK_W)
    wmask = woffs < W

    # per-channel contiguous base for this (b,h) row, at w = woffs
    #   addr_c = (b*C + c)*HW + h*W + woffs      (HW folded via C*H*W below)
    rowbase_x = b * (C * H * W) + h * W          # adds c*H*W inside loop
    CHW = H * W                                   # channel stride

    s12 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    s11 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    s22 = tl.zeros((BLOCK_W,), dtype=tl.float32)

    for c in tl.range(0, C):
        cb = rowbase_x + c * CHW
        off = cb + woffs
        m = wmask
        a = tl.load(X1 + off, mask=m, other=0.0)
        bb = tl.load(X2 + off, mask=m, other=0.0)
        s12 += a * bb
        s11 += a * a
        s22 += bb * bb

    denom = tl.sqrt(s11) * tl.sqrt(s22) + eps
    sim = s12 / denom
    xr = tl.maximum(tl.minimum(sim, 6.0), 0.0)     # ReLU6

    # output (B, H, W):  out[b,h,w] flat = r*W + woffs   (r = b*H + h)
    ooff = r * W + woffs
    tl.store(OUT + ooff, xr, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        shape = x1.shape
        # reference tensor is 4D (B, C, H, W); reduce over dim 1.
        B = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]

        x1c = x1.contiguous()
        x2c = x2.contiguous()
        out = torch.empty((B, H, W), dtype=x1.dtype, device=x1.device)

        eps = 1e-8

        # pick a power-of-2 w-tile that keeps the w-grid small and vector width sane
        BW = 32
        while BW < W:
            BW *= 2
        BW = W if (W & (W - 1)) == 0 else BW      # exact pow2 W used directly
        if BW < 1:
            BW = 1

        ROWS = B * H
        nwb = (W + BW - 1) // BW

        _cosre6_coalesced[(ROWS, nwb)](
            x1c, x2c, out,
            H, W, C,
            eps,
            BLOCK_W=BW,
        )
        return out


def get_inputs():
    return [torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)]


def get_init_inputs():
    return []
