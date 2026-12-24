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
# Layout: x1[b,c,h,w] flat = (b*C + c)*HW + h*W + w,  HW = H*W.
# For a fixed (b,h) row and a contiguous block of w, each channel c is a *contiguous*
# vector -> fully coalesced loads.  Grid = (row = b*H+h, w-block); loop over c inside.
# Whole pow2-W row handled by one program when W is a power of two (fastest, one load/chan).


@triton.jit
def _cosre6_coalesced(X1, X2, OUT,
                      H, W, C,
                      eps,
                      BLOCK_W: tl.constexpr):
    r = tl.program_id(0)          # row over B*H ; b = r//H, h = r%H
    wb = tl.program_id(1)         # w-block index

    b = r // H
    h = r % H

    woffs = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = woffs < W

    rowbase_x = b * (C * H * W) + h * W          # + c*CHW added per channel
    CHW = H * W                                   # channel stride in flat space

    s12 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    s11 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    s22 = tl.zeros((BLOCK_W,), dtype=tl.float32)

    for c in tl.range(0, C):
        off = rowbase_x + c * CHW + woffs
        a = tl.load(X1 + off, mask=wmask, other=0.0)
        bb = tl.load(X2 + off, mask=wmask, other=0.0)
        s12 += a * bb
        s11 += a * a
        s22 += bb * bb

    denom = tl.sqrt(s11) * tl.sqrt(s22) + eps
    sim = s12 / denom
    xr = tl.maximum(tl.minimum(sim, 6.0), 0.0)     # ReLU6

    ooff = r * W + woffs                            # out[b,h,w] flat, r = b*H + h
    tl.store(OUT + ooff, xr, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        shape = x1.shape
        B = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]

        x1c = x1.contiguous()
        x2c = x2.contiguous()
        out = torch.empty((B, H, W), dtype=x1.dtype, device=x1.device)

        eps = 1e-8

        # Tile the whole W row in one program when W is a power of two (reference W=256);
        # otherwise fall back to a fixed 128-wide coalesced tile tiled across nwb blocks.
        is_pow2 = (W & (W - 1)) == 0 and W >= 1
        BW = W if is_pow2 else 128
        BW = 1 if BW < 1 else BW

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
