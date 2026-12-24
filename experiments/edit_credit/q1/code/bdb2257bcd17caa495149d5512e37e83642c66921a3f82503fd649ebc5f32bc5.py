import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logconv_kernel_v3(
    x_ptr, w_ptr, b_ptr, o_ptr,
    N, C, H, W, Ho, Wo, Co,
    kH, kW, pH, pW,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
):
    pt = tl.program_id(0)
    ni = tl.program_id(1)
    co = tl.program_id(2)

    mt = (Ho + BM - 1) // BM
    pm = pt // mt
    pn = pt % mt

    mi = pm * BM + tl.arange(0, BM)
    ni2 = pn * BN + tl.arange(0, BN)
    mm = mi < Ho
    nm = ni2 < Wo

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for kw in range(0, kW):
        for kh in range(0, kH):
            for c in range(0, CI):
                im = mi - pH + kh
                inw = ni2 - pW + kw
                mask = (im >= 0) & (im < H) & (inw >= 0) & (inw < W) & mm & nm
                addr = ((ni * C + c) * H + im[:, None]) * W + inw[None, :]
                xv = tl.load(x_ptr + addr, mask=mask, other=1.0)
                xv = tl.log(xv)
                wi = ((co * C + c) * kH + kh) * kW + kw
                wv = tl.load(w_ptr + wi)
                acc += xv * wv

    bv = tl.load(b_ptr + co)
    acc += bv

    oa = ((ni * CO + co) * Ho + mi[:, None]) * Wo + ni2[None, :]
    tl.store(o_ptr + oa, acc, mask=mm[:, None] & nm[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = stride
        self.padding = tuple(padding)
        self.has_bias = bias
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=bias,
        )

    def forward(self, x):
        w = self.conv2d.weight
        b = self.conv2d.bias
        N, C, H, W = x.shape
        Co = self.out_channels
        kH, kW = self.kernel_size
        pH, pW = self.padding
        s = self.stride
        Ho = (H + 2 * pH - kH) // s + 1
        Wo = (W + 2 * pW - kW) // s + 1
        out = torch.empty((N, Co, Ho, Wo), dtype=x.dtype, device=x.device)
        BM = 64
        BN = 64
        mt = (Ho + BM - 1) // BM
        nt = (Wo + BN - 1) // BN
        grid = (mt * nt, N, Co)
        _logconv_kernel_v3[grid](
            x, w, b, out,
            N, C, H, W, Ho, Wo, Co,
            kH, kW, pH, pW,
            BM=BM, BN=BN, CI=C, CO=Co,
            num_warps=8,
        )
        return out
