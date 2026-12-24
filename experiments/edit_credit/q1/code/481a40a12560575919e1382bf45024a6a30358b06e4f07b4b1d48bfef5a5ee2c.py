import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Out, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    step = num * BLOCK
    for base in range(pid * BLOCK, total, step):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        tl.store(Out + offs, tl.log(x), mask=mask)


@triton.jit
def _conv2d_kernel(X, W, Bias, Out,
                   N, C, H, Wd, OH, OW,
                   KH, KW, PH, PW,
                   OC, OHW,
                   BC: tl.constexpr, BHW: tl.constexpr):
    # X: [N, C, H, Wd]  (log of input)
    # W: [OC, C, KH, KW]
    # Bias: [OC]
    # Out: [N, OC, OH, OW]
    # grid: (N * OC * (OH*OW // BHW),)
    pid = tl.program_id(0)
    num_hw = OHW // BHW
    hw_idx = pid // (N * OC)
    rem = pid % (N * OC)
    oc = rem // N
    n = rem % N

    hw0 = hw_idx * BHW
    hw = hw0 + tl.arange(0, BHW)
    oh = hw // OW
    ow = hw % OW

    ih = oh[:, None] - PH + tl.arange(0, KH)[None, :]   # [BHW, KH]
    iw = ow[:, None] - PW + tl.arange(0, KW)[None, :]   # [BHW, KW]
    smask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)  # [BHW, KH, KW]

    acc = tl.zeros((BHW,), dtype=tl.float32)
    for c in range(0, C, BC):
        cb = c + tl.arange(0, BC)
        xptr = X + n * C * H * Wd
        xoff = (cb[None, :, None, None] * H * Wd
                + ih[:, None, :, None] * Wd
                + iw[:, None, None, :])
        xmask = smask[:, None, :, :] & (cb[None, :, None, None] < C)
        x = tl.load(xptr + xoff, mask=xmask, other=0.0)   # [BHW, BC, KH, KW]
        wptr = W + oc * C * KH * KW
        woff = (cb[:, None, None] * KH * KW
                + tl.arange(0, KH)[None, :, None] * KW
                + tl.arange(0, KW)[None, None, :])
        w = tl.load(wptr + woff)                          # [BC, KH, KW]
        acc += tl.sum(x * w[None, :, :, :], axis=(1, 2, 3))

    bias = tl.load(Bias + oc)
    acc += bias
    tl.store(Out + (n * OC + oc) * OHW + hw, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        oc = self.conv2d.out_channels
        kh, kw = self.conv2d.kernel_size
        s = self.conv2d.stride[0]
        ph, pw = self.conv2d.padding
        oh = (h + 2 * ph - kh) // s + 1
        ow = (w + 2 * pw - kw) // s + 1

        logx = torch.empty_like(x)
        total = x.numel()
        _log_kernel[(256,)](x, logx, total, BLOCK=4096)

        weight = self.conv2d.weight
        if self.conv2d.bias is not None:
            bias_t = self.conv2d.bias
        else:
            bias_t = torch.zeros(oc, device=x.device, dtype=x.dtype)

        out = torch.empty(n, oc, oh, ow, device=x.device, dtype=x.dtype)
        BHW = 64
        grid = (n * oc * ((oh * ow) // BHW),)
        _conv2d_kernel[grid](logx, weight, bias_t, out,
                             n, c, h, w, oh, ow, kh, kw, ph, pw, oc, oh * ow,
                             BC=3, BHW=BHW, num_warps=4)
        return out
