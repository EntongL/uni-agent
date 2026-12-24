import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_conv_kernel(X, W, Bias, Out,
                     C, H, Wd, KH, KW, PH, PW,
                     OC, OH, OW, OHW,
                     BHW: tl.constexpr):
    # Fused log + 2D convolution (single pass over the input).
    # X:   [C, H, Wd]   (one image, log computed inline)
    # W:   [OC, C, KH, KW]
    # Bias:[OC]
    # Out: [OC, OH, OW]
    # grid: (OC * (OH*OW // BHW),)
    pid = tl.program_id(0)
    num_hw = OHW // BHW
    hw_idx = pid // OC
    oc = pid % OC

    ar_oh = tl.arange(0, OH)
    ar_ow = tl.arange(0, OW)
    lin = ar_oh[:, None] * OW + ar_ow[None, :]
    mask = lin >= hw_idx * BHW
    offs = tl.cumsum(mask, 0) - 1 + hw_idx * BHW
    oh = offs // OW
    ow = offs % OW

    ih = oh[None, :, None] - PH + tl.arange(0, KH)[None, None, :]
    iw = ow[None, :, None] - PW + tl.arange(0, KW)[None, None, :]
    svalid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)  # [1, BHW, KH, KW]

    acc = tl.zeros((BHW,), dtype=tl.float32)
    for c in range(0, C):
        cbase = c * H * Wd
        xoff = cbase + ih * Wd + iw
        x = tl.load(X + xoff, mask=svalid, other=1.0)     # [1, BHW, KH, KW]
        wptr = W + oc * C * KH * KW
        woff = (c * KH * KW
                + tl.arange(0, KH)[None, :, None] * KW
                + tl.arange(0, KW)[None, None, :])
        w = tl.load(wptr + woff)                          # [KH, KW]
        acc += tl.sum(tl.log(x) * w[None, :, :], axis=(0, 2, 3))

    bias = tl.load(Bias + oc)
    acc += bias
    tl.store(Out + oc * OHW + offs, acc, mask=offs < OHW)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kernel_size
        self.stride = stride
        self.ph, self.pw = padding
        self.has_bias = bias

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        oc = self.out_channels
        kh, kw = self.kh, self.kw
        s = self.stride
        ph, pw = self.ph, self.pw
        oh = (h + 2 * ph - kh) // s + 1
        ow = (w + 2 * pw - kw) // s + 1

        weight = torch.empty(oc, c, kh, kw, device=x.device, dtype=x.dtype)
        torch.nn.init.kaiming_uniform_(weight, a=5 ** 0.5)
        bound = (1.0 / (c * kh * kw)) ** 0.5
        bias = torch.empty(oc, device=x.device, dtype=x.dtype)
        if self.has_bias:
            bias.uniform_(-bound, bound)
        else:
            bias.zero_()

        out = torch.empty(n, oc, oh, ow, device=x.device, dtype=x.dtype)
        BHW = 64
        grid = (n * oc * ((oh * ow) // BHW),)
        for i in range(n):
            _log_conv_kernel[grid](x[i], weight, bias, out[i],
                                   c, h, w, kh, kw, ph, pw,
                                   oc, oh, ow, oh * ow,
                                   BHW=BHW, num_warps=4)
        return out
