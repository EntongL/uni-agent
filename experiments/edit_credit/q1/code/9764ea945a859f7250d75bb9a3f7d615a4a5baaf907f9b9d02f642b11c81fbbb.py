import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, L, N: tl.constexpr, C: tl.constexpr, H: tl.constexpr,
                Wd: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (H * Wd)
    hw = pid % (H * Wd)
    h = hw // Wd
    w = hw % Wd
    off = n * C * H * Wd + h * Wd + w
    for c in range(C):
        tl.store(L + off + c * H * Wd, tl.log(tl.load(X + off + c * H * Wd)))


@triton.jit
def _conv_kernel(L, W, Bias, Out,
                 C: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                 OC: tl.constexpr, H: tl.constexpr, Wd: tl.constexpr,
                 OH: tl.constexpr, OW: tl.constexpr, OHW: tl.constexpr,
                 M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 NH: tl.constexpr, NW: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr):
    # im2col x GEMM.  L:[N,C,H,Wd] (log), W:[OC,C,KH,KW], Bias:[OC], Out:[N,OC,OH,OW]
    pid = tl.program_id(0)
    num_w = OW // BW if False else (OW // (OW // NW))
    num_h = OH // (OH // NH)
    n = pid // (num_h * num_w)
    rem = pid % (num_h * num_w)
    oh0 = (rem // num_w) * (OH // NH)
    ow0 = (rem % num_w) * (OW // NW)

    ohb = tl.arange(0, M)
    owb = tl.arange(0, N)
    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)
    # receptive-field source coords for the spatial tile [M, N, KH, KW]
    ih = oh0 + ohb[:, None, None] - 1 + kh[None, None, :]
    iw = ow0 + owb[None, :, None] - 2 + kw[None, None, :]
    valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
    lin = ih * Wd + iw
    c0 = tl.arange(0, C)
    for kb in range(K // C):
        c = c0 + kb * C
        lptr = L + n * C * H * Wd + c[None, None, None, None] * H * Wd + lin
        a = tl.load(lptr, mask=valid, other=0.0)                 # [M,N,KH,KW]
        a = tl.reshape(a, (M, N, C * KH * KW))
        acol = tl.permute(a, (0, 2, 1))                          # [M, C*Kh*Kw, N]
        for ob in range(OC // BN):
            oc = ob * BN + tl.arange(0, BN)
            b = tl.reshape(W + oc[:, None, None, None] * C * KH * KW
                           + (c[None, :, None, None] * KH * KW
                              + kh[None, None, :, None] * KW
                              + kw[None, None, None, :]), (K, BN))
            prod = tl.dot(acol, b)                                # [M, N, BN]
            acc = tl.permute(prod, (0, 2, 1))                     # [M, BN, N]
            acc += tl.load(Bias + oc)[:, None]
            tl.store(Out + n * OC * OHW + oc[None, :, None] * OHW
                     + (oh0 + ohb[:, None, None]) * OW
                     + (ow0 + owb[None, None, :]), acc)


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
        logx = torch.empty_like(x)
        weight = self._w.to(dev, dt)
        bias = (self._b.to(dev, dt) if self._b is not None
                else torch.zeros(oc, device=dev, dtype=dt))
        out = torch.empty(n, oc, oh, ow, device=dev, dtype=dt)

        M, N = 16, 16
        BN = 64
        NH, NW = oh // M, ow // N
        K = c * kh * kw
        _log_kernel[(n * h * w,)](x, logx, N=n, C=c, H=h, Wd=w, BLK=1)
        _conv_kernel[(n * NH * NW,)](logx, weight, bias, out,
                                     C=c, KH=kh, KW=kw, OC=oc, H=h, Wd=w,
                                     OH=oh, OW=ow, OHW=oh * ow,
                                     M=M, N=N, K=K, NH=NH, NW=NW,
                                     BM=M, BN=BN, num_warps=4)
        return out
