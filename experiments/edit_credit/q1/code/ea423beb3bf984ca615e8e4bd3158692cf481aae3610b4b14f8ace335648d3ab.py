import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Out, total, BLOCK: tl.constexpr):
    # Elementwise natural log. Fixed grid of 256 programs; tiles are looped
    # with tl.num_programs(0).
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
    # X:   [N, C, H, Wd]   log(input)
    # W:   [OC, C, KH, KW]
    # Bias:[OC]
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
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kernel_size
        self.stride = stride
        self.ph, self.pw = padding
        self.has_bias = bias
        # Convolution weights live as parameters so nn.Module machinery moves
        # them with the model; the forward computation itself is in Triton.
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, self.kh, self.kw))
        self.bias = nn.Parameter(torch.empty(out_channels))

    def _ensure_init(self, device, dtype):
        if self.weight.dtype == dtype and self.weight.device.type == device.type:
            return
        torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = (1.0 / (self.in_channels * self.kh * self.kw)) ** 0.5
        if self.has_bias:
            self.bias.uniform_(-bound, bound)
        else:
            self.bias.zero_()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        oc = self.out_channels
        kh, kw = self.kh, self.kw
        s = self.stride
        ph, pw = self.ph, self.pw
        oh = (h + 2 * ph - kh) // s + 1
        ow = (w + 2 * pw - kw) // s + 1

        self._ensure_init(x.device, x.dtype)
        weight = self.weight.to(x.dtype)
        bias_t = self.bias.to(x.dtype) if self.has_bias else torch.zeros(oc, device=x.device, dtype=x.dtype)

        logx = torch.empty_like(x)
        total = x.numel()
        _log_kernel[(256,)](x, logx, total, BLOCK=4096)

        out = torch.empty(n, oc, oh, ow, device=x.device, dtype=x.dtype)
        BHW = 64
        grid = (n * oc * ((oh * ow) // BHW),)
        _conv2d_kernel[grid](logx, weight, bias_t, out,
                             n, c, h, w, oh, ow, kh, kw, ph, pw, oc, oh * ow,
                             BC=3, BHW=BHW, num_warps=4)
        return out
