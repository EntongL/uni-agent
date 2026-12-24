import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tc_conv_kernel(Xp, Wp, OUTp, Cin, kH, kW, H, W, oH, oW, sh, sw, ph, pw, opx, opy):
    b = tl.program_id(0)
    c = tl.program_id(1)
    r0 = tl.program_id(2) * 64
    q0 = tl.program_id(3) * 64
    rw = tl.arange(0, 64)
    qv = tl.arange(0, 64)
    r = r0 + rw
    q = q0 + qv
    iHc = tl.maximum(tl.minimum((r - kH + 1 + ph) // sh, (r - opx) // sh), 0)
    iWc = tl.maximum(tl.minimum((q - kW + 1 + pw) // sw, (q - opy) // sw), 0)
    iHc = tl.minimum(iHc, H - 1)
    iWc = tl.minimum(iWc, W - 1)
    wb = c * (Cin * kH * kW)
    for i in tl.static_range(Cin):
        for kx in tl.static_range(kH):
            for ky in tl.static_range(kW):
                ih = iHc - ky
                iw = iWc - kx
                m1 = (ih >= 0) & (iw >= 0) & (ih < H) & (iw < W) & (r < oH) & (q < oW)
                xv = tl.load(Xp + (b * Cin + i) * (H * W) + ih * W + iw, mask=m1, other=0.0)
                wv = tl.load(Wp + wb + i * (kH * kW) + kx * kW + ky)
                tl.store(OUTp + (b * 16 + c) * (oH * oW) + r * oW + q, xv * wv, mask=m1)


@triton.jit
def _tc_biascumsum_kernel(OUTp, Bp, oH, oW):
    b = tl.program_id(0)
    r0 = tl.program_id(1) * 64
    q0 = tl.program_id(2) * 64
    rw = tl.arange(0, 64)
    qv = tl.arange(0, 64)
    r = r0 + rw
    q = q0 + qv
    inm = (r < oH) & (q < oW)
    inm2 = inm[:, None] & inm[None, :]
    HW = oH * oW
    co = tl.arange(0, 16)
    P = tl.load(OUTp + (b * 16 + co) * HW + r[:, None] * oW + q[None, :], mask=inm2, other=0.0)
    co2 = tl.arange(0, 16)
    Mrow = (co2 <= 15).to(tl.float32)
    S = tl.dot(P, Mrow)
    cb = tl.arange(0, 16)
    bv = tl.load(Bp + cb)
    acc = S + bv
    tl.store(OUTp + (b * 16 + cb) * HW + r[:, None] * oW + q[None, :], acc, mask=inm2)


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
        w = self.conv_transpose.weight
        out = torch.zeros((B, Cout, oH, oW), dtype=x.dtype, device=x.device)
        flat = out.view(B, Cout, oH * oW)
        g1 = (Cout, B, oH // 64, oW // 64)
        g2 = (B, oH // 64, oW // 64)
        _tc_conv_kernel[g1](x, w, flat, Cin, K, K, H, W, oH, oW, sh, sw, ph, pw, opx, opy)
        _tc_biascumsum_kernel[g2](flat, self.bias, oH, oW)
        return out
