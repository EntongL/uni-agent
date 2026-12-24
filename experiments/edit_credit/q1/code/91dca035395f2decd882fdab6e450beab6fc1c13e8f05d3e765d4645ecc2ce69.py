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
    # pid0 -> batch b, pid1 -> unfold channel k=(ch,ph,pw) (contiguous),
    # pid2 -> output row oh.  One program computes the OW output columns for
    # one (b, k, oh); each element is a masked gather from the receptive input
    # pixel of (oh, ow) at this kernel offset, then ReLU'd.
    b = tl.program_id(0)
    k = tl.program_id(1)
    oh = tl.program_id(2)

    KS2 = KS * KS
    ch = k // KS2
    sp = k - ch * KS2
    ph = sp // KS
    pw = sp - ph * KS

    ow = tl.arange(0, BLK_OW)
    om = ow < OW

    pr = oh * S + ph * D - P
    pc = ow * S + pw * D - P
    lm = om & (pr >= 0) & (pr < H) & (pc >= 0) & (pc < W)

    xv = tl.load(X + ((b * C + ch) * H + pr) * W + pc, mask=lm, other=0.0)
    tl.store(Y + (b * (C * KS2) + k) * L + oh * OW + ow, tl.maximum(xv, 0.0), mask=lm)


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
        grid = (N, C * KS * KS, OH)
        _relu_unfold_kernel[grid](x, out, C, H, W, KS, D, P, S, OH, OW, L,
                                  BLK_OW=BLK_OW)
        return out
