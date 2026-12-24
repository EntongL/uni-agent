import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, Y,
                        C, H, W,
                        KS, D, P, S,
                        OW, L,
                        BLK_OW: tl.constexpr):
    b = tl.program_id(0)
    k = tl.program_id(1)
    oh = tl.program_id(2)
    ob = tl.program_id(3)

    KS2 = KS * KS
    ch = k // KS2
    sp = k - ch * KS2
    ph = sp // KS
    pw = sp - ph * KS

    # contiguous output columns within row oh
    off_ow = ob + tl.arange(0, BLK_OW)
    owm = off_ow < OW

    # receptive input pixel for output (oh, off_ow) at kernel offset (ph,pw)
    pr = oh * S + ph * D - P
    pc = off_ow * S + pw * D - P

    rowok = (pr >= 0) & (pr < H)
    inmask = owm & rowok & (pc >= 0) & (pc < W)

    xptr = X + ((b * C + ch) * H + pr) * W + pc
    xval = tl.load(xptr, mask=inmask, other=0.0)
    r = tl.maximum(xval, 0.0)

    off_l = oh * OW + off_ow
    yptr = Y + (b * (C * KS2) + k) * L + off_l
    tl.store(yptr, r, mask=owm)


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

        BLK_OW = 32
        ow_tiles = (OW + BLK_OW - 1) // BLK_OW
        grid = (N, C * KS * KS, OH, ow_tiles)
        _relu_unfold_kernel[grid](x, out, C, H, W, KS, D, P, S, OW, L, BLK_OW=BLK_OW)
        return out
