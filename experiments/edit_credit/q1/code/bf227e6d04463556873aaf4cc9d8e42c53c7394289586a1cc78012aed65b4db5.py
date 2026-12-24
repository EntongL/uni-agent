import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_dot_kernel(X, WT, Y,
                     C, IC: tl.constexpr, OC: tl.constexpr,
                     K: tl.constexpr, HH: tl.constexpr, WW: tl.constexpr,
                     S: tl.constexpr, P: tl.constexpr,
                     HO: tl.constexpr, WO: tl.constexpr,
                     R: tl.constexpr, Q: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (HO * WO)
    hw = pid % (HO * WO)
    ho = hw // WO
    wo = hw % WO
    r = tl.arange(0, R)
    q = tl.arange(0, Q)
    rm = r < R
    qm = q < Q
    xoff = (n * (HH * WW * C) + (ho * S - P) * (WW * C) + (wo * S - P) * C) + (q[None, :] * (WW * C) + r[:, None]) * C
    xv = tl.load(X + xoff, mask=(rm[:, None] & qm[None, :]), other=0.0)
    woff = ((ho * S - P) * WW + (wo * S - P)) * (IC * OC) + (q[None, :] * (WW * C) + r[:, None]) * C
    wv = tl.load(WT + woff, mask=(rm[:, None] & qm[None, :]), other=0.0)
    yv = tl.dot(wv, xv)
    o = tl.arange(0, OC)
    tl.store(Y + (n * HO + ho) * (WO * OC) + wo * OC + o, yv)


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

        X = x.permute(0, 2, 3, 1).contiguous().reshape(B, H, W, C).reshape(B, H * W * C)
        WT = self.conv.weight.reshape(OC, C, KH, KW).permute(2, 3, 1, 0).reshape(-1)
        WT = WT.reshape(KH * KW * C * OC)

        Y = torch.empty((B, HO, WO, OC), device=dev, dtype=torch.float32)
        _conv_dot_kernel[(B * HO * WO,)](X, WT, Y, C, IC=C, OC=OC, K=KH, HH=H, WW=W,
                                         S=S, P=P, HO=HO, WO=WO, R=KH * KW * C, Q=OC)
        convNCHW = Y.permute(0, 3, 1, 2)
        z = convNCHW + self.bias.view(OC, 1, 1)
        s = torch.sigmoid(z)
        return torch.min(s, dim=1)[0]
