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
    #   X:   [N, C, H, Wd]   (log applied inline)
    #   W:   [OC, C, KH, KW]
    #   Bias:[OC]
    #   Out: [N, OC, OH, OW]
    # grid: (N * (OH//BH) * (OW//BW),)
    # Each program handles a (BOC x BH x BW) output tile. For every output
    # location it gathers the compact (C x KH x KW) receptive field, applies
    # log, and reduces against the per-channel weights. All arange extents are
    # constexpr so the kernel is fully static / safe.
    pid = tl.program_id(0)
    num_w = OW // BW
    num_h = OH // BH
    n = pid // (num_h * num_w)
    rem = pid % (num_h * num_w)
    oh0 = (rem // num_w) * BH
    ow0 = (rem % num_w) * BW

    boc_ar = tl.arange(0, BOC)
    c_ar = tl.arange(0, C)
    kh_ar = tl.arange(0, KH)
    kw_ar = tl.arange(0, KW)
    bh_ar = tl.arange(0, BH)
    bw_ar = tl.arange(0, BW)

    oc_base = (pid % (OC // BOC)) * BOC

    for ohb in range(0, BH):
        for owb in range(0, BW):
            oh = oh0 + ohb
            ow = ow0 + owb
            # receptive field: [C, KH, KW]
            ih = oh - PH + kh_ar[None, :]
            iw = ow - PW + kw_ar[None, :]
            svalid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
            xoff = c_ar[:, None, None] * H * Wd + ih * Wd + iw
            logx = tl.log(tl.load(X + n * C * H * Wd + xoff,
                                  mask=svalid, other=1.0))  # [C,KH,KW]
            # weights: [BOC, C, KH, KW]
            woff = (boc_ar[:, None, None, None] * C * KH * KW
                    + c_ar[None, :, None, None] * KH * KW
                    + kh_ar[None, None, :, None] * KW
                    + kw_ar[None, None, None, :])
            w = tl.load(W + oc_base * C * KH * KW + woff)
            acc = tl.sum(w * logx[None, :, :, :], axis=(1, 2, 3))  # [BOC]
            acc += tl.load(Bias + oc_base + boc_ar)
            tl.store(Out + n * OC * OHW
                     + (oc_base + boc_ar) * OHW + oh * OW + ow, acc)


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
