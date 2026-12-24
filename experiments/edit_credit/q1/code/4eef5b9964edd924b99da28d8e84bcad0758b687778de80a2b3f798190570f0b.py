import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, Y,
                        C, H, W,
                        KS, D, P, S,
                        OH, OW, L,
                        BLK: tl.constexpr):
    # pid0 -> batch b, pid1 -> unfold channel k=(ch,ph,pw) (contiguous),
    # pid2 -> contiguous output-row block.  OW is a power of two >= the tile,
    # so the full OW-wide arange tiles into BLK contiguous output rows; each
    # (k, oh) gathers OW contiguous input pixels.
    b = tl.program_id(0)
    k = tl.program_id(1)
    blk = tl.program_id(2)

    KS2 = KS * KS
    ch = k // KS2
    sp = k - ch * KS2
    ph = sp // KS
    pw = sp - ph * KS

    r = tl.arange(0, OW)
    om = r < OW

    pr0 = (blk * BLK) * S + ph * D - P
    pc0 = pw * D - P
    yb = (b * (C * KS2) + k) * L

    for i in tl.static_range(BLK):
        oh = blk * BLK + i
        okr = oh < OH
        r0 = i * OW
        pr = pr0 + r0 * S
        om2 = om & okr
        pc = r0 * S + r * S + pc0
        colok = (pc >= 0) & (pc < W)
        lm = om2 & (pr >= 0) & (pr < H) & colok
        xv = tl.load(X + ((b * C + ch) * H + pr) * W + pc, mask=lm, other=0.0)
        tl.store(Y + yb + (r0 + r), tl.maximum(xv, 0.0), mask=lm)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        N, C, H, W = x.shape
        KS = self.kernel_size
        D = self.dilation
        P = self.padding
        S = self.stride

        OH = (H + 2 * P - D * (KS - 1) - 1) // S + 1
        OW = (W + 2 * P - D * (KS - 1) - 1) // S + 1
        L = OH * OW

        out = torch.empty((N, C * KS * KS, L), device=x.device, dtype=x.dtype)

        # constexpr BLK: power-of-two output-row tile whose 3-D program count
        # N * (C*KS^2) * ceil(OH/BLK) stays <= 65535; BLK divides OW.
        BLK = triton.next_power_of_2(OW)
        oh_tiles = (OH + BLK - 1) // BLK
        while (N * (C * KS * KS) * oh_tiles) > 65535:
            BLK = BLK * 2
            oh_tiles = (OH + BLK - 1) // BLK

        grid = (N, C * KS * KS, oh_tiles)
        _relu_unfold_kernel[grid](x, out, C, H, W, KS, D, P, S, OH, OW, L,
                                  BLK=BLK)
        return out
