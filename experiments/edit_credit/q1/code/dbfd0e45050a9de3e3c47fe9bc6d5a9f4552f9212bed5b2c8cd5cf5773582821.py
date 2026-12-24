import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, Y,
                        C, H, W,
                        KS, D, P, S,
                        OH, OW, L,
                        BLK_L: tl.constexpr):
    b = tl.program_id(0)
    k = tl.program_id(1)
    base = tl.program_id(2)

    KS2 = KS * KS
    ch = k // KS2
    sp = k - ch * KS2
    ph = sp // KS
    pw = sp - ph * KS

    # deindex contiguous output columns -> (oh, ow)
    off_l = base + tl.arange(0, BLK_L)
    lmask = off_l < L
    ohc = off_l // OW
    owp = off_l - ohc * OW

    # receptive input pixel for output (ohc,owp) at kernel offset (ph,pw)
    pr = ohc * S + ph * D - P
    pc = owp * S + pw * D - P

    inmask = lmask & (pr >= 0) & (pr < H) & (pc >= 0) & (pc < W)

    xptr = X + ((b * C + ch) * H + pr) * W + pc
    xval = tl.load(xptr, mask=inmask, other=0.0)
    r = tl.maximum(xval, 0.0)

    yptr = Y + (b * (C * KS2) + k) * L + off_l
    tl.store(yptr, r, mask=lmask)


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

        BLK_L = 128
        base_per_tile = (L + BLK_L - 1) // BLK_L
        grid = (N, C * KS * KS, base_per_tile)
        _relu_unfold_kernel[grid](x, out, C, H, W, KS, D, P, S, OH, OW, L, BLK_L=BLK_L)
        return out
