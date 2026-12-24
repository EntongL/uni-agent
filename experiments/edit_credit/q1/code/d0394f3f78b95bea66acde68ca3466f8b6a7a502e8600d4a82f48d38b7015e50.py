import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_nhwc_kernel(X, WT, Y,
                        N, H, W,
                        IC: tl.constexpr, OC: tl.constexpr,
                        KH: tl.constexpr, KW: tl.constexpr,
                        SH: tl.constexpr, SW: tl.constexpr,
                        PH: tl.constexpr, PW: tl.constexpr):
    pid = tl.program_id(0)
    Hout = (H + 2 * PH - KH) // SH + 1
    Wout = (W + 2 * PW - KW) // SW + 1
    n = pid // (Hout * Wout)
    hw = pid % (Hout * Wout)
    ho = hw // Wout
    wo = hw % Wout

    ic = tl.arange(0, IC)
    oc = tl.arange(0, OC)
    acc = tl.zeros((OC,), dtype=tl.float32)
    for kh in tl.range(0, KH):
        for kw in tl.range(0, KW):
            xh = ho * SH - PH + kh
            xw = wo * SW - PW + kw
            xbase = ((n * H + xh) * W + xw) * IC
            xin = tl.load(X + xbase + ic)
            wgt = tl.load(WT + ((kh * KW + kw) * IC + ic)[:, None] + oc[None, :])
            acc += tl.sum(xin[:, None] * wgt, 0)
    ybase = ((n * Hout + ho) * Wout + wo) * OC
    tl.store(Y + ybase + oc, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        OC = self.conv.out_channels
        KH = KW = self.conv.kernel_size[0]
        S = self.conv.stride[0]
        P = self.conv.padding[0]
        HO = (H + 2 * P - KH) // S + 1
        WO = (W + 2 * P - KW) // S + 1
        dev = x.device

        Xnhwc = x.permute(0, 2, 3, 1).contiguous().reshape(B, H, W, C)
        WT = self.conv.weight.permute(2, 3, 0, 1).contiguous().reshape(KH * KW, C, OC)

        Y = torch.empty((B, HO, WO, OC), device=dev, dtype=torch.float32)
        _conv2d_nhwc_kernel[(B * HO * WO,)](Xnhwc, WT, Y, B, H, W,
                                            IC=C, OC=OC, KH=KH, KW=KW,
                                            SH=S, SW=S, PH=P, PW=P)

        convNCHW = Y.permute(0, 3, 1, 2).reshape(B, OC, HO, WO)
        sig = torch.sigmoid(convNCHW)
        out = torch.min(sig, dim=1)[0]
        return out
