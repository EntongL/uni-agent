import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, Y,
                        C, H, W,
                        KS, D, P, S,
                        OH, OW, L,
                        RPP: tl.constexpr, BLK_OW: tl.constexpr):
    b = tl.program_id(0)
    k = tl.program_id(1)
    tile = tl.program_id(2)

    KS2 = KS * KS
    ch = k // KS2
    sp = k - ch * KS2
    ph = sp // KS
    pw = sp - ph * KS

    owp = tl.arange(0, BLK_OW)
    owm = owp < OW

    for r in tl.static_range(RPP):
        oh = tile * RPP + r
        oh_ok = oh < OH

        # receptive input pixel for output (oh, owp) at kernel offset (ph,pw)
        pr = oh * S + ph * D - P
        pc = owp * S + pw * D - P

        rowok = oh_ok & (pr >= 0) & (pr < H)
        inmask = owm & rowok & (pc >= 0) & (pc < W)

        xptr = X + ((b * C + ch) * H + pr) * W + pc
        xval = tl.load(xptr, mask=inmask, other=0.0)
        rrow = tl.maximum(xval, 0.0)

        off_l = oh * OW + owp
        yptr = Y + (b * (C * KS2) + k) * L + off_l
        tl.store(yptr, rrow, mask=owm & oh_ok)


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

        BLK_OW = max(triton.next_power_of_2(OW), 16)
        # choose rows-per-program so total programs stay <= 65535
        rpp = 1
        while (N * (C * KS * KS) * ((OH + rpp - 1) // rpp)) > 65535:
            rpp += 1
        oh_tiles = (OH + rpp - 1) // rpp
        grid = (N, C * KS * KS, oh_tiles)
        _relu_unfold_kernel[grid](x, out, C, H, W, KS, D, P, S, OH, OW, L,
                                  RPP=rpp, BLK_OW=BLK_OW)
        return out
