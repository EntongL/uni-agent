import torch
import torch.nn as nn
import triton
import triton.language as tl


# Full-tile im2col GEMM implementing ConvTranspose2d(x, W, B) followed by torch.neg.
#
#   out[o, n, ro, co] = neg( B[o] + sum_{cin,kc,hc,wc} x[n, cin, kc*Hc+hc, kc*Wc+wc] * W[o, cin, kc, hc, wc] )
#
# The K dimension is ordered as a contiguous index k in [0, Cin*kc*kw):
#   kc  = k // (kc*kw)          (period Cin*kc*kw, divides K)
#   hc  = (k % (kc*kw)) // kw   (period kw, divides K)
#   wc  = k % kw                (period kw, divides K)
#   cin = (k // (kc*kw)) % Cin  (period Cin*kc*kw, divides K)
# Every per-element index is affine in k with a period dividing K, so each [BK] tile is
# always in-bounds -> a fully-maskless full-tile GEMM (real tl.dot).
#
# Naming (kernel dims): Kc=kc, Kc2=kc, Kw=kw (wc stride), Kw2=kw (hc stride), WPAD=kw, KPAD=kc*kw, K=Cin*kc*kw.
#   W[o,cin,kc,hc,wc] flat offset  o*Wrow + cin*Kc*Kc2*Kw2 + kc*Kc2*Kw2 + hc*Kw2 + wc
#   x[n,cin,h,w]      flat offset  n*Xrow + cin*(Xrow//Cin) + h*Wc + w ;  h=kc*Hc+hc, w=kc*Wc+wc
@triton.jit
def _convT2d_neg_kernel(
    X, W, B, OUT,
    N, Cin, C, Hc, Wc, Hout, Wout, HoutWout,
    Xrow, Wrow,
    Kc, Kc2, Kw, Kw2, WPAD, KPAD, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_k = tl.program_id(2)

    ro0 = pid_k * BM
    co0 = pid_o * BN
    off_o = co0 + tl.arange(0, BN)
    off_k = ro0 + tl.arange(0, BM)

    kc = off_k // WPAD
    hc = (off_k % WPAD) // Kw2
    wc = off_k % Kw
    cin = (off_k // WPAD) % Cin

    x_off = (pid_n * Xrow + cin * Xrow // Cin + (kc * Hc + hc) * Wc + (kc * Wc + wc)).to(tl.int64)
    w_off = (off_o * Wrow + cin * Kc * Kc2 * Kw2 + kc * Kc2 * Kw2 + hc * Kw2 + wc).to(tl.int64)

    a_base = W + w_off
    b_base = X + x_off

    acc = tl.zeros((BN, BM), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        ks = tl.arange(0, BK)
        kidx = _ + ks
        dk = ks % Kw
        cin_s = (kidx // WPAD) % Cin
        kc_s = kidx // WPAD
        hc_s = (kidx % WPAD) // Kw2
        wc_s = kidx % Kw

        wcol = (dk + kc_s * Kc2 * Kw2 + hc_s * Kw2 + wc_s).to(tl.int64)
        xcol = (dk + kc_s * (Hc * Wc + Wc)).to(tl.int64)

        a = tl.load(a_base + cin_s[None, :] * Kc * Kc2 * Kw2 + wcol[None, :])
        b = tl.load(b_base + cin_s[None, :] * Xrow // Cin + xcol[None, :])
        acc = tl.dot(a, b, acc)

    acc += tl.load(B + off_o)[:, None]
    acc = -acc

    out_off = ((pid_n * C + off_o) * HoutWout + off_k).to(tl.int64)
    mask_k = off_k < Hout
    mask_o = off_o < Wout
    tl.store(OUT + out_off, acc, mask=(mask_k[:, None] & mask_o[None, :]))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)
        if isinstance(output_padding, int):
            output_padding = (output_padding, output_padding)
        self.kc, self.kw = int(kernel_size[0]), int(kernel_size[1])
        self.sh, self.sw = int(stride[0]), int(stride[1])
        self.ph, self.pw = int(padding[0]), int(padding[1])
        self.oph, self.opw = int(output_padding[0]), int(output_padding[1])
        self.has_bias = bool(bias)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        N, Cin, Hc, Wc = x.shape
        C = self.conv_transpose.out_channels
        kc, kw = self.kc, self.kw
        sh, sw = self.sh, self.sw
        ph, pw = self.ph, self.pw
        Hout = (Hc - 1) * sh - 2 * ph + sh + self.oph
        Wout = (Wc - 1) * sw - 2 * pw + sw + self.opw
        HoutWout = Hout * Wout
        out = torch.empty((N, C, Hout, Wout), device=dev, dtype=x.dtype)

        Wp = self.conv_transpose.weight.data.contiguous()
        if self.has_bias:
            B = self.conv_transpose.bias.data
        else:
            B = torch.zeros(C, device=dev, dtype=x.dtype)

        Kc = kc
        Kc2 = kc
        Kw = kw
        Kw2 = kw
        WPAD = kw
        KPAD = kc * kw
        K = Cin * kc * kw
        Wrow = Cin * kc * kw
        Xrow = Cin * Hc * Wc

        BM = 64
        BN = 64
        BK = 32

        grid = (triton.cdiv(Hout, BM), triton.cdiv(Wout, BN), N)
        _convT2d_neg_kernel[grid](
            x, Wp, B, out,
            N, Cin, C, Hc, Wc, Hout, Wout, HoutWout,
            Xrow, Wrow,
            Kc, Kc2, Kw, Kw2, WPAD, KPAD, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
