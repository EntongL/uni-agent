import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT2d_neg_kernel(
    x, w, b, o,
    B, Cin, Cout, Hin, Win, Hout, Wout,
    K: tl.constexpr,
    Sh: tl.constexpr,
    Sw: tl.constexpr,
    Ph: tl.constexpr,
    Pw: tl.constexpr,
    BC: tl.constexpr,
    TH: tl.constexpr,
    TW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_bh = tl.program_id(2)
    pid_bw = tl.program_id(3)
    BC2: tl.constexpr = BC
    TH2: tl.constexpr = TH
    TW2: tl.constexpr = TW
    R: tl.constexpr = BC2 // 2
    R2: tl.constexpr = R * R
    h0 = pid_bh * TH2
    w0 = pid_bw * TW2
    ohb = h0 + tl.arange(0, TH2)
    owb = w0 + tl.arange(0, TW2)
    ohh = ohb[:, None]
    oww = owb[None, :]
    ci = tl.arange(0, Cin)
    cci = tl.arange(0, BC2)
    xbase = x + pid_b * (Cin * Hin * Win)
    wbase = w + cci[None, None, None, None] * (Cin * K * K)
    acc = tl.zeros((BC2, TH2, TW2), dtype=tl.float32)
    for r in tl.static_range(R):
        for q in tl.static_range(R):
            kh = 2 * r
            kw = 2 * r + 1
            ixs = ohh + Sh * (kh - Ph) + Ph - kh
            iys = oww + Sw * (kw - Pw) + Pw - kw
            mx = (ixs >= 0) & (ixs < Hin) & (iys >= 0) & (iys < Win)
            mxr = tl.reshape(mx, (TH2 * TW2, 1))
            mxb = tl.broadcast_to(mxr, (TH2 * TW2, Cin))
            ixsc = tl.reshape(ixs, (TH2 * TW2, 1))
            iysc = tl.reshape(iys, (TH2 * TW2, 1))
            xb = xbase + ixsc * Win + iysc
            xv = tl.load(xb[None, None, :, :] + ci[None, None, :, None], mask=mxb, other=0.0)
            wv = tl.load(wbase + (kh * K + kw) * Cin + ci[None, None, :, None],
                         mask=cci[None, None, None, :] < Cout, other=0.0)
            acc += xv * wv
    obase = o + pid_b * (Cout * Hout * Wout) + cci[None, None, None] * (Hout * Wout)
    tl.store(obase + ohb[:, None, None] * Wout + owb[:, None, None], acc)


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

    def forward(self, x):
        conv = self.conv_transpose
        B, Cin, Hin, Win = x.shape
        Cout = conv.out_channels
        k = conv.kernel_size
        kh, kw = (k if isinstance(k, (tuple, list)) else (k, k))
        s = conv.stride
        Sh, Sw = (s if isinstance(s, (tuple, list)) else (s, s))
        p = conv.padding
        Ph, Pw = (p if isinstance(p, (tuple, list)) else (p, p))
        op = conv.output_padding
        oph, opw = (op if isinstance(op, (tuple, list)) else (op, op))
        if conv.bias is not None:
            bias = conv.bias
        else:
            bias = torch.zeros(Cout, dtype=x.dtype, device=x.device)
        Hout = (Hin - 1) * Sh - 2 * Ph + kh + oph
        Wout = (Win - 1) * Sw - 2 * Pw + kw + opw
        K = kh
        TH = 32
        TW = 32
        BC = 32
        x2 = x.reshape(B * Cin, Hin, Win)
        Wp = conv.weight.permute(1, 2, 3, 0).reshape(Cin, K, K, Cout)
        bias = bias.reshape(Cout)
        out = torch.empty((B, Cout, Hout, Wout), dtype=x.dtype, device=x.device)
        _convT2d_neg_kernel[(B, Cout, Hout // TH, Wout // TW)](
            x2, Wp, bias, out,
            B, Cin, Cout, Hin, Win, Hout, Wout,
            K, Sh, Sw, Ph, Pw, BC, TH, TW,
        )
        return out
