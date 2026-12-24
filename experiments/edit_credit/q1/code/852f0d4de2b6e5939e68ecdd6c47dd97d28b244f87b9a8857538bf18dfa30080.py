import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConvTranspose2d(x, W, B) then torch.neg, as a scalar-K im2col GEMM (no loop).
#
#   out[o, n, ro, co] = neg( B[o] + sum_{cin,kc,hc,wc} x[n,cin,kc*Hc+hc,kc*Wc+wc] * W[o,cin,kc,hc,wc] )
#
# Each program computes a BM x BN tile of output pixels x channels.  All reduction dims
# (cin,kc,hc) are captured as SCALARS for the fixed (off_k, off_o); only the innermost wc
# is a vector axis [BK=Kw].  Hence a/b are built from scalar K-terms (exactly like the
# off_o/off_k base pattern) plus ONE vector term (wc) -> no per-column K decomposition,
# no loop, no colliding vector spans.
#
#   W[o,cin,kc,hc,wc] flat = o*Wrow + cin*Kc*Kc2*Kw2 + kc*Kc2*Kw2 + hc*Kw2 + wc
#   x[n,cin,h,w]       flat = n*Xrow + cin*(Xrow//Cin) + h*Wc + w ;  h=kc*Hc+hc, w=kc*Wc+wc
#   Wc2w = Kw*Hc*Wc + Kw*Wc   (per-kc step of x)
#   Kc2w = Kw*Hc*Wc           (per-hc step of x)
@triton.jit
def _convT2d_neg_kernel(
    X, W, B, OUT,
    N, Cin, C, Hc, Wc, Hout, Wout, HoutWout,
    Xrow, Wrow, Wc2w, Kc2w,
    Kc, Kc2, Kw, Kw2, WPAD,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_k = tl.program_id(2)

    off_o = pid_o * BN + tl.arange(0, BN)
    off_k = pid_k * BM + tl.arange(0, BM)
    kc = off_k // WPAD
    hc = (off_k % WPAD) // Kw2
    wc0 = off_k % Kw
    cin = (off_k // WPAD) % Cin

    # scalar-K base pointers
    x_base = (pid_n * Xrow + cin * Xrow // Cin + (kc * Hc + hc) * Wc + (kc * Wc + wc0)).to(tl.int64)
    w_base = (off_o * Wrow + cin * Kc * Kc2 * Kw2 + kc * Kc2 * Kw2 + hc * Kw2 + wc0).to(tl.int64)

    wcol = tl.arange(0, BK) + 1
    xcol = wcol * Wc2w + (wcol - 1) * Kc2w

    a = tl.load(W + (w_base[:, None] + wcol[None, :]))
    b = tl.load(X + (x_base[:, None] + xcol[None, :]))
    acc = tl.dot(a, b)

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
        Wrow = Cin * kc * kw
        Xrow = Cin * Hc * Wc
        Wc2w = kw * Hc * Wc + kw * Wc
        Kc2w = kw * Hc * Wc

        BM = 64
        BN = 64
        BK = kw

        grid = (triton.cdiv(Hout, BM), triton.cdiv(Wout, BN), N)
        _convT2d_neg_kernel[grid](
            x, Wp, B, out,
            N, Cin, C, Hc, Wc, Hout, Wout, HoutWout,
            Xrow, Wrow, Wc2w, Kc2w,
            Kc, Kc2, Kw, Kw2, WPAD,
            BM=BM, BN=BN, BK=BK,
        )
        return out
