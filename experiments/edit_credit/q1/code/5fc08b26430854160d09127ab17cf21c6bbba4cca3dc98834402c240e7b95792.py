import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_dot_kernel(X, W, OUT,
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
    b0 = (ho * S - P) * (WW * C) + (wo * S - P) * C
    r = tl.arange(0, R)
    q = tl.arange(0, Q)
    xmask = (r < R) & (q < Q)
    xv = tl.load(X + n * (HH * WW * C) + b0 + (q[None, :] * (WW * C) + r[:, None]) * C,
                 mask=xmask[None, :], other=0.0)
    wv = tl.load(W + n * ((HH * WW) * OC) + (ho * WO + wo) * OC + q[None, :] * (WW * C) + r[:, None] * C,
                 mask=xmask[None, :], other=0.0)
    cv = tl.dot(wv, xv)
    o = tl.arange(0, OC)
    tl.store(OUT + (n * HO + ho) * WO * OC + wo * OC + o, cv)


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

        X = x.permute(0, 2, 3, 1).contiguous().reshape(B, H, W, C)
        X = X.reshape(B, H * W * C)
        Wv = self.conv.weight.reshape(OC, C, KH, KW).permute(2, 3, 1, 0).reshape(-1)
        Wv = Wv.reshape(B, KH, KW, C, OC).reshape(-1)

        OUT = torch.empty((B, HO, WO, OC), device=dev, dtype=torch.float32)
        R = KH * KW * C
        Q = OC
        _conv_dot_kernel[(B * HO * WO,)](X, Wv, OUT,
                                         C, IC=C, OC=OC, K=KH, HH=H, WW=W,
                                         S=S, P=P, HO=HO, WO=WO,
                                         R=R, Q=Q)
        Y = OUT.permute(0, 3, 1, 2)
        bias = self.bias.view(OC, 1, 1)
        y = Y + bias
        s = torch.sigmoid(y)
        return torch.min(s, dim=1)[0]
