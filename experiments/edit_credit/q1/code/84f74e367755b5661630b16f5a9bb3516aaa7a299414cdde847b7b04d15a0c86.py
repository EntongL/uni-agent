import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _convT2d_neg_kernel(
    x, w, b, o,
    Cin,
    Cout,
    H_in, W_in,
    K, S, Ph, Pw,
    H_out, W_out,
    TH, TW,
    BC: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    oh = pid_h * TH + tl.arange(0, TH)
    ow = pid_w * TW + tl.arange(0, TW)
    co = tl.arange(0, BC)
    ci = tl.arange(0, Cin)

    acc = tl.zeros((TH, TW, BC), dtype=tl.float32)

    # ---- bias term: out += -bias[co] (bias independent of oh,ow) ----
    bias_term = tl.zeros((TH, TW, BC), dtype=tl.float32)
    for cc in tl.static_range(BC):
        bv = tl.load(b + cc)
        bias_term += tl.where(co == cc, bv, 0.0)[None, None, :]
    acc += bias_term

    # ---- 16 taps: out[b,co,oh,ow] += - sum_ci x[b,ci,ih,iw] * w[co,ci,kh,kw] ----
    for kt in tl.static_range(K * K):
        kh_t = kt // K
        kw_t = kt % K
        ih = oh - (kh_t - 1) - Ph
        iw = ow - (kw_t - 1) - Pw
        v = (ci % S == 0)
        ihd = tl.where(v, ih // S, 0)
        iwd = tl.where(v, iw // S, 0)
        v = v & (ihd >= 0) & (ihd < H_in) & (iwd >= 0) & (iwd < W_in)
        xv = tl.load(x + ci[None, None, :] * (H_in * W_in) + ihd[:, None, None] * W_in + iwd[:, None, None],
                     mask=v[:, :, None], other=0.0)
        wv = tl.load(w + co[None, None, :] * (Cin * K * K) + ci[None, :, None] * (K * K) + (kh_t * K + kw_t))
        acc += xv * wv[None, :, :]

    optr = o + co[None, None, :] * (H_out * W_out) + oh[:, None, None] * W_out + ow[:, None, None]
    omask = (oh < H_out)[:, None, None] & (ow < W_out)[:, None, None]
    tl.store(optr, acc, mask=omask)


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
            x=x, w=weight, b=bias, o=out,
            Cin=Cin, Cout=Cout,
            H_in=Hin, W_in=Win,
            K=kh, S=sh, Ph=ph, Pw=pw,
            H_out=Hout, W_out=Wout,
            TH=TH, TW=TW,
            BC=BC,
        )
        return out
