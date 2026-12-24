import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _convT2d_neg_kernel(
    x, w, b, o,
    Cin,
    H_in, W_in,
    K, S, Ph, Pw,
    H_out, W_out,
    TH: tl.constexpr,
    TW: tl.constexpr,
    BC: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    oh = pid_h * TH + tl.arange(0, TH)
    ow = pid_w * TW + tl.arange(0, TW)
    i = tl.arange(0, TH)
    j = tl.arange(0, TW)
    c = tl.arange(0, Cin)
    oh2 = tl.broadcast_to(oh[:, None], (TH, TW))
    ow2 = tl.broadcast_to(ow[None, :], (TH, TW))
    cin = tl.broadcast_to(c[None, None, :], (TH, TW, Cin))
    K2 = K * K

    # per output-channel co (BC >= Cout; masked)
    for co in tl.static_range(BC):
        woff = co * K2
        # bias: out += -bias[co]
        bv = tl.load(b + co)
        bias2 = tl.where(co < BC, bv, 0.0)
        acc = tl.full((TH, TW), -bias2, dtype=tl.float32)
        for ci in tl.static_range(Cin):
            if (ci % S) == 0:
                for kh_t in tl.static_range(K):
                    for kw_t in tl.static_range(K):
                        wv = tl.load(w + woff + ci * K2 + kh_t * K + kw_t)
                        ih = oh2 - (kh_t - 1) - Ph
                        iw = ow2 - (kw_t - 1) - Pw
                        ihd = ih // S
                        iwd = iw // S
                        valid = (ihd >= 0) & (ihd < H_in) & (iwd >= 0) & (iwd < W_in)
                        xv = tl.load(x + cin + ihd * W_in + iwd, mask=valid, other=0.0)
                        acc += xv * wv
        omask = (oh2 < H_out) & (ow2 < W_out)
        tl.store(o + co * (H_out * W_out) + oh2 * W_out + ow2, acc, mask=omask)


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
        B, Cin, Hin, Win = x.shape
        conv = self.conv_transpose
        Cout = conv.out_channels
        k = conv.kernel_size
        kh, kw = (k if isinstance(k, (tuple, list)) else (k, k))
        s = conv.stride
        sh, sw = (s if isinstance(s, (tuple, list)) else (s, s))
        p = conv.padding
        ph, pw = (p if isinstance(p, (tuple, list)) else (p, p))
        op = conv.output_padding
        oph, opw = (op if isinstance(op, (tuple, list)) else (op, op))
        bias = conv.bias if conv.bias is not None else torch.zeros(Cout, dtype=x.dtype, device=x.device)
        weight = conv.weight

        Hout = (Hin - 1) * sh - 2 * ph + kh + oph
        Wout = (Win - 1) * sw - 2 * pw + kw + opw

        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()

        out = torch.empty((B, Cout, Hout, Wout), dtype=x.dtype, device=x.device)

        TH = 32
        TW = 32
        BC = max(triton.next_power_of_2(Cout), 16)

        grid = (B, (Hout + TH - 1) // TH, (Wout + TW - 1) // TW)
        _convT2d_neg_kernel[grid](
            x, weight, bias, out,
            Cin,
            Hin, Win,
            kh, kw, sh, sw, ph, pw,
            Hout, Wout,
            TH=TH, TW=TW, BC=BC,
        )
        return out
