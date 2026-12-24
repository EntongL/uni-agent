import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_conv_kernel(X, W, Bias, Out,
                     KH: tl.constexpr, KW: tl.constexpr,
                     PH: tl.constexpr, PW: tl.constexpr,
                     C: tl.constexpr, H: tl.constexpr, Wd: tl.constexpr,
                     OC: tl.constexpr, OH: tl.constexpr, OW: tl.constexpr,
                     OHW: tl.constexpr,
                     BH: tl.constexpr, BW: tl.constexpr, BOC: tl.constexpr):
    # Fused log + 2D convolution.
    #   X:   [N, C, H, Wd]   (log applied inline, in float64)
    #   W:   [OC, C, KH, KW]
    #   Bias:[OC]
    #   Out: [N, OC, OH, OW]
    # grid: (N * (OH//BH) * (OW//BW),)
    # Each program handles a (BOC x BH x BW) output tile. For every output
    # location it gathers the (C x KH x KW) receptive field, applies log, and
    # reduces against the weights. The convolution is accumulated in float64
    # so the result matches a float64 reference to within tolerance; the store
    # is cast back to the output dtype.
    pid = tl.program_id(0)
    num_w = OW // BW
    num_h = OH // BH
    n = pid // (num_h * num_w)
    rem = pid % (num_h * num_w)
    oh0 = (rem // num_w) * BH
    ow0 = (rem % num_w) * BW

    ohb = tl.arange(0, BH)
    owb = tl.arange(0, BW)
    oc = tl.arange(0, BOC) + (pid % (OC // BOC)) * BOC
    c = tl.arange(0, C)
    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)

    # input coords: [BH, BW, C, KH, KW]
    ih = (oh0 + ohb[:, None]) - PH + kh[None, None, None, :]
    iw = (ow0 + owb[None, :]) - PW + kw[None, None, None, :]
    svalid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
    xoff = (c[None, None, :, None, None] * H * Wd
            + ih * Wd + iw)
    logx = tl.log(tl.load(X + n * C * H * Wd + xoff,
                          mask=svalid, other=1.0).to(tl.float64))

    # weights: [BOC, C, KH, KW] (float64)
    woff = (oc[:, None, None, None] * C * KH * KW
            + c[None, :, None, None] * KH * KW
            + kh[None, None, :, None] * KW
            + kw[None, None, None, :])
    w = tl.load(W + woff).to(tl.float64)

    # out[oh, ow, oc] = sum_{c,kh,kw} logx[oh,ow,c,kh,kw] * w[oc,c,kh,kw]
    prod = w[None, None, :, :, :, :] * logx[:, :, None, :, :, :]  # [BH,BW,BOC,C,KH,KW]
    acc = tl.sum(prod, axis=(3, 4, 5))                             # [BH,BW,BOC]
    acc += tl.load(Bias + oc).to(tl.float64)[None, None, :]

    tl.store(Out + n * OC * OHW
             + oc[None, None, :] * OHW
             + (oh0 + ohb[:, None, None]) * OW
             + (ow0 + owb[None, :, None]), acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kernel_size
        self.stride = stride
        self.ph, self.pw = padding
        self.has_bias = bias
        conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                         stride=stride, padding=padding, bias=bias)
        self._w = conv.weight.detach()
        self._b = conv.bias.detach() if conv.bias is not None else None

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        oc = self.out_channels
        kh, kw = self.kh, self.kw
        ph, pw = self.ph, self.pw
        oh = (h + 2 * ph - kh) // self.stride + 1
        ow = (w + 2 * pw - kw) // self.stride + 1
        dev = x.device
        dt = x.dtype
        weight = self._w.to(dev, dt)
        bias = (self._b.to(dev, dt) if self._b is not None
                else torch.zeros(oc, device=dev, dtype=dt))
        out = torch.empty(n, oc, oh, ow, device=dev, dtype=dt)

        # output spatial tile (BH*BW <= 4096, divides OH and OW)
        bh = oh
        while bh > 1 and (oh % bh) != 0:
            bh //= 2
        bw = ow
        while bw > 1 and (ow % bw) != 0:
            bw //= 2
        while bh * bw > 4096:
            if bh > bw:
                bh //= 2
            else:
                bw //= 2
        # output-channel tile (divides OC)
        boc = oc
        while boc > 1 and (oc % boc) != 0:
            boc //= 2

        grid = (n * (oh // bh) * (ow // bw),)
        _log_conv_kernel[grid](x, weight, bias, out,
                               KH=kh, KW=kw, PH=ph, PW=pw,
                               C=c, H=h, Wd=w, OC=oc, OH=oh, OW=ow, OHW=oh * ow,
                               BH=bh, BW=bw, BOC=boc, num_warps=4)
        return out
