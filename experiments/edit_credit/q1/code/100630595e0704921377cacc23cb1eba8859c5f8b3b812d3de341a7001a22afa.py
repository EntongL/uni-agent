import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    import triton.ops as _trops
except Exception:  # pragma: no cover
    _trops = None

NEG_INF = float('-inf')


@triton.jit
def _fused_sigmoid_min_kernel(SIG, OUT,
                              HW: tl.constexpr, OC: tl.constexpr,
                              HWB: tl.constexpr, OCB: tl.constexpr,
                              N: tl.constexpr):
    pn = tl.program_id(0)
    poh = tl.program_id(1)
    pow = tl.program_id(2)
    hwb = pow * HWB + tl.arange(0, HWB)
    ocb = poh * OCB + tl.arange(0, OCB)
    sig = tl.load(SIG + pn * (HW * OC) + hwb[None, :] * OC + ocb[:, None],
                  mask=(ocb[:, None] < OC) & (hwb[None, :] < HW), other=NEG_INF)
    sig = tl.sigmoid(sig)
    sig = tl.where(ocb[:, None] < OC, sig, NEG_INF)
    r = tl.min(sig, 0)
    tl.atomic_min(OUT + pn * HW + hwb, r)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias_shape = bias_shape
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        dev = x.device
        OC = self.conv.out_channels
        KH = KW = self.conv.kernel_size[0]
        S = self.conv.stride[0]
        P = self.conv.padding[0]
        HO = (H + 2 * P - KH) // S + 1
        WO = (W + 2 * P - KW) // S + 1
        HW = HO * WO
        N = B * HW

        xp = x.reshape(B, C, H * W).permute(0, 2, 1).contiguous().view(-1, C)
        wv = self.conv.weight.reshape(OC, C, KH * KW).permute(2, 0, 1).contiguous().view(-1, C)
        b1 = self.conv.bias.reshape(-1).contiguous()

        convBHWOC = F.conv2d(xp, wv, None, stride=1, padding=0).view(N, OC)
        sig = convBHWOC.reshape(N, OC) + b1.reshape(1, OC)

        sigf = sig.contiguous()
        outf = torch.full((N,), NEG_INF, device=dev, dtype=torch.float32)
        hwB = 16
        ocB = 16
        nHW = HW // hwB
        nOC = (OC + ocB - 1) // ocB
        grid = (B, nOC, nHW)
        _fused_sigmoid_min_kernel[grid](sigf, outf,
                                        HW=HW, OC=OC, HWB=hwB, OCB=ocB, N=N)
        return outf.reshape(B, HO, WO)
