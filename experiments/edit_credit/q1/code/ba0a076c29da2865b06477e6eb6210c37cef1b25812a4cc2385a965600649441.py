import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, Y,
                        C, H, W,
                        KS, D, P, S,
                        OH, OW, L,
                        BLK_OW: tl.constexpr):
    # pid0 -> batch b, pid1 -> unfold channel k=(ch,ph,pw) contiguous,
    # pid2 -> contiguous block of output rows oh.  One program covers a
    # contiguous run of oh rows; each oh is a single vector load/store.
    b = tl.program_id(0)
    k = tl.program_id(1)
    blk = tl.program_id(2)

    KS2 = KS * KS
    ch = k // KS2
    sp = k - ch * KS2
    ph = sp // KS
    pw = sp - ph * KS

    r = tl.arange(0, BLK_OW)
    rm = r < OW

    # input pixel row/col for output (oh, ow) at this (ph, pw): pr = oh*S + ph*D - P
    oh0 = blk * BLK_OW
    ow0 = oh0 * S + ph * D - P
    pc0 = pw * D - P

    for oh in tl.static_range(BLK_OW):
        om = oh < (OH - oh0)
        pr = ow0 + oh * S
        pc = r * S + pc0
        lm = rm & om & (pr >= 0) & (pr < H) & (pc >= 0) & (pc < W)
        # one vector gather over the OW contiguous input pixels of pixel row pr
        xv = tl.load(X + ((b * C + ch) * H + pr) * W + pc, mask=lm, other=0.0)
        tl.store(Y + (b * (C * KS2) + k) * L + (oh0 + oh) * OW + r,
                 tl.maximum(xv, 0.0), mask=lm)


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

        # constexpr BLK_OW: smallest power-of-two tile covering the OW rows,
        # capped so the 3-D program count stays under 65535 (N*K2*OH/BLK_OW <= 65535).
        # For the target shape this yields BLK_OW=4 -> grid (32,144,8) = 36864.
        blk = triton.next_power_of_2(OW)
        while (N * (C * KS * KS) * ((OH + blk - 1) // blk)) > 65535:
            blk = blk * 2
        oh_tiles = (OH + blk - 1) // blk
        grid = (N, C * KS * KS, oh_tiles)
        _relu_unfold_kernel[grid](x, out, C, H, W, KS, D, P, S, OH, OW, L,
                                  BLK_OW=blk)
        return out
