import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tconv_cumsum_kernel(Xp, Wp, Bp, OUTp,
                         B, Cin, Cout, H, W, oH, oW,
                         sh, sw, ph, pw, opx, opy, kH, kW):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hh = tl.program_id(2)
    hw = tl.program_id(3)
    cN = tl.program_id(4)
    HW = oH * oW
    r0 = hh * 32
    r = r0 + tl.arange(0, 32)
    q = hw * 32 + tl.arange(0, 32)
    m2 = (r < oH) & (q < oW)
    m2 = m2[:, None] & m2[None, :]
    iHc = tl.minimum(tl.maximum(tl.floor_divide(r - (kH - 1) + ph, sh), 0),
                     tl.floor_divide(r - opx, sh))
    iWc = tl.minimum(tl.maximum(tl.floor_divide(q - (kW - 1) + pw, sw), 0),
                     tl.floor_divide(q - opy, sw))
    iHc = tl.minimum(iHc, H - 1)
    iWc = tl.minimum(iWc, W - 1)
    xrow = (b * Cin) * H * W + iHc * W + iWc
    wb = c * (Cin * kH * kW)
    for i in tl.static_range(Cin):
        for kx in tl.static_range(kH):
            for ky in tl.static_range(kW):
                ih = iHc - ky
                iw = iWc - kx
                m1 = (ih >= 0) & (iw >= 0) & (ih < H) & (iw < W) & m2
                xv = tl.load(Xp + xrow + i * (H * W) + ih * W + iw, mask=m1, other=0.0)
                wv = tl.load(Wp + wb + i * (kH * kW) + kx * kW + ky)
                if cN == 0:
                    bv = tl.load(Bp + c)
                    base = xv * wv + bv
                else:
                    base = xv * wv
                tl.store(OUTp + (b * Cout + c) * HW + r * oW + q, base, mask=m2)
    tl.debug_barrier()
    co = tl.arange(0, 16)
    M = co[:, None] <= c
    v = tl.load(OUTp + (b * Cout + co[None, :]) * HW + r[:, None] * oW + q[None, :],
                mask=(co[None, :] < Cout) & m2, other=0.0)
    cs = tl.sum(tl.where(M, v, 0.0), 0)
    tl.store(OUTp + (b * Cout + c) * HW + r * oW + q, cs, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding)

    def forward(self, x):
        B, Cin, H, W = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        sh = sw = self.stride
        ph = pw = self.padding
        opx = opy = self.output_padding
        oH = (H - 1) * sh + 2 * ph - K + 1 + opy
        oW = (W - 1) * sw + 2 * pw - K + 1 + opx
        HW = oH * oW
        dev = x.device
        w = self.conv_transpose.weight
        out = torch.empty((B, Cout, oH, oW), dtype=x.dtype, device=dev)
        outc = out.reshape(B, Cout, HW)
        nCHW = (HW // 1024) * 1024
        S1 = torch.zeros((B, Cout, nCHW), dtype=x.dtype, device=dev)
        _tconv_cumsum_kernel[(B, Cout, (oH + 31) // 32, (oW + 31) // 32, 16)](
            x, w, self.bias, S1, B, Cin, Cout, H, W, oH, oW, sh, sw, ph, pw, opx, opy, K, K)
        outc[:, :, :nCHW].copy_(S1)
        if nCHW < HW:
            ref = torch.empty((B, Cout, HW - nCHW), dtype=x.dtype, device=dev)
            _tconv_cumsum_kernel[(B, Cout, (oH + 31) // 32, (oW + 31) // 32, 16)](
                x, w, self.bias, ref, B, Cin, Cout, H, W, oH, oW, sh, sw, ph, pw, opx, opy, K, K)
            outc[:, :, nCHW:].copy_(ref)
        return out
