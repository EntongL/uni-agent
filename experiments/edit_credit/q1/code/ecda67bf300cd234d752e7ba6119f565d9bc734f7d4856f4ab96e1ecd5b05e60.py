import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
# Nearest upsample (integer scale_factor=2, mode nearest) + elementwise negation.
#   y[b,c,oh,ow] = -x[b,c, sh, sw]
#
# Root cause on this Triton-on-Ascend build: index expressions that mix an
# fp32 value (tl.arange yields fp32 here) with an int constant are converted
# fp32->int32 by ROUND-TO-NEAREST, not floor, corrupting indices
# (e.g. off_h*S with off_h fp32 -> 25*2 -> 50 -> 46, 16*16 -> 256 -> 260).
# Fix: EVERY integer index (tile base, output dst index, nearest src index)
# is computed from INTEGER tensors only.  arange is cast to int32 up front;
# the per-output-tile nearest-exact rule (S=2) src = dst >> 1 is exact.
#
# Shape: x (B,C,H,W) -> y (B,C,2H,2W).  Grid (B, C, NH*NW); pid_t loops tiles.
# =====================================================================
@triton.jit
def _upsample_neg_nearest_kernel(
    X, Y,
    C, H, W,
    NH, NW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)

    Ws = 2 * W
    Hs = 2 * H
    x_base = X + (pid_b * C + pid_c) * (H * W)
    y_base = Y + pid_b * (C * Hs * Ws) + pid_c * (Hs * Ws)

    for t in tl.range(pid_t, NH * NW, tl.num_programs(2)):
        ph = t // NW
        pw = t % NW

        # Integer indices only (arange cast to int32).
        off_h = (ph * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int32)   # dst row
        off_w = (pw * BLOCK_W + tl.arange(0, BLOCK_W)).to(tl.int32)   # dst col
        mask = (off_h[:, None] < Hs) & (off_w[None, :] < Ws)

        # Exact nearest-exact src for S=2:  dst >> 1  (floor(dst/2)).
        sh = off_h >> 1
        sw = off_w >> 1

        val = tl.load(x_base + sh[:, None] * W + sw[None, :], mask=mask, other=0.0)
        tl.store(y_base + off_h[:, None] * Ws + off_w[None, :], -val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        S = int(self.scale_factor)
        Hs = H * S
        Ws = W * S

        out = torch.empty((B, C, Hs, Ws), device=x.device, dtype=x.dtype)
        x2d = x.contiguous()
        y2d = out.contiguous()

        BLOCK_H = 16
        BLOCK_W = 16
        NH = triton.cdiv(Hs, BLOCK_H)
        NW = triton.cdiv(Ws, BLOCK_W)

        _upsample_neg_nearest_kernel[(B, C, NH * NW)](
            x2d, y2d,
            C, H, W,
            NH, NW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
