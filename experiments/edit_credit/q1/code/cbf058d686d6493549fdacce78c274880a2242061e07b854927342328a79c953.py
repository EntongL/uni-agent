import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _cvt_row(a, N: tl.constexpr, O: tl.constexpr):
    return tl.broadcast_to(a[:, None], (N, O))


@triton.jit
def _cvt_col(a, N: tl.constexpr, O: tl.constexpr):
    return tl.broadcast_to(a[None, :], (N, O))


@triton.jit
def _convT_gather(
    X, W, BIAS, OUT,
    Cin, Cout,
    Hin, Win,
    Ho, Wo,
    kH, kW,
    stride,
    pad,
    o_pad,
    N: tl.constexpr,
    O: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    b = tl.program_id(2)

    n = pid_n * N + tl.arange(0, N)
    o = pid_o * O + tl.arange(0, O)

    n_in = n < Cout
    xwN = (n + pad) // stride - kW + 1
    o_in = o < Wo
    o_ok = o < (Wo - o_pad)
    oN = o_in & o_ok

    # full-shape (N,O) arrays
    n_in2 = _cvt_row(n_in, N, O)
    oN2 = _cvt_col(oN, N, O)
    xwN2 = _cvt_row(xwN, N, O)
    o2 = _cvt_col(o, N, O)
    n2 = _cvt_row(n, N, O)
    n0 = n[0]
    n0b = n0 * tl.zeros((N, O), tl.int32)
    o0b = o2[0]

    store_mask = n_in2 & oN2

    acc = tl.zeros((N, O), dtype=tl.float32)

    for ic in range(0, Cin):
        for kh in range(0, kH):
            for kw in range(0, kW):
                # full-shape input coords
                xh = o2 + ((pad - kh) - o0b)
                xw = xwN2 + ((-kw) - n0b)

                xh_ok = (xh >= 0) & (xh < Hin)
                xw_ok = (xw >= 0) & (xw < Win)
                valid = xh_ok & xw_ok
                valid = valid & n_in2 & oN2

                # full-shape x pointer: X[((b*Cin+ic)*Hin + xh)*Win + xw]
                xb = n0b + ((b * Cin + ic) * Hin + (pad - kh) - o0b) * Win
                xp = xb + (xh * Win) + xw
                x = tl.load(X + xp, mask=valid, other=0.0)  # (N,O)

                # full-shape w pointer: W[((ic*Cout+n)*kH+kh)*kW+kw]
                wb = n0b + ((ic * Cout + n0) * kH + kh) * kW + kw
                wp = wb + ((Cout * kH * kW) * n2) + (-kw)
                w = tl.load(W + wp, mask=n_in2, other=0.0)  # (N,O)
                w2 = _cvt_row(w, N, O)

                term = x * w2
                acc = acc + term

    # bias: BIAS[n]
    bpb = n0b + n0
    bp = bpb + n2
    biasv = tl.load(BIAS + bp, mask=n_in2, other=0.0)  # (N,O)
    biasv2 = _cvt_row(biasv, N, O)

    out = -(acc + biasv2)

    # out ptr: OUT[((b*Cout+n)*Ho + o)*Wo]
    ob = n0b + ((b * Cout + n0) * Ho + o0b)
    op = ob + (Cout * Ho * Wo * n2) + o2
    tl.store(OUT + op, out, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias

    def forward(self, x):
        B, Cin, Hin, Win = x.shape
        Cout = self.out_channels
        kH = self.kernel_size
        kW = self.kernel_size
        s = self.stride
        pad = self.padding
        o_pad = self.output_padding

        Ho = (Hin - 1) * s - 2 * pad + kH + o_pad
        Wo = (Win - 1) * s - 2 * pad + kW + o_pad

        out = torch.empty((B, Cout, Ho, Wo), device=x.device, dtype=x.dtype)

        w = self.conv_transpose.weight.contiguous()
        bias = self.conv_transpose.bias
        if bias is None:
            bias = torch.zeros(Cout, device=x.device, dtype=x.dtype)
        bias = bias.contiguous()
        x = x.contiguous()

        BN = 32
        BO = 32
        grid = (triton.cdiv(Cout, BN), triton.cdiv(Wo, BO), B)
        _convT_gather[grid](
            x, w, bias, out,
            Cin, Cout,
            Hin, Win,
            Ho, Wo,
            kH, kW,
            s,
            pad,
            o_pad,
            BN,
            BO,
        )
        return out
