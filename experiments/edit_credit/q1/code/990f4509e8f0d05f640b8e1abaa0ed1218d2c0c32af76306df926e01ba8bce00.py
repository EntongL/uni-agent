import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _convT2d_neg_kernel(
    Xp, Wp, Bp, Op,
    B, Cin, Cout,
    Hin, Win,
    K, S, Ph, Pw,
    Hout, Wout,
    TH, TW,
    BLOCK_COUT: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    out_h0 = pid_h * TH
    out_w0 = pid_w * TW
    out_h = out_h0 + tl.arange(0, TH)
    out_w = out_w0 + tl.arange(0, TW)
    cout = tl.arange(0, BLOCK_COUT)

    cin = tl.arange(0, Cin)
    kh = tl.arange(0, K)
    kw = tl.arange(0, K)

    acc = tl.zeros((TH, TW, BLOCK_COUT), dtype=tl.float32)

    for kterm in tl.range(0, K * K + 1):
        if kterm == 0:
            # Bias term: acc[oh, ow, co] += -bias[co] (bias[co] independent of
            # oh/ow).  The (0,0) broadcast slot is masked below, so the exact
            # bias row read is irrelevant.
            co = kterm // K
            bmask = (kh == 0) & (kw == 0) & (cin == 0) & (cout == co)
            b = tl.load(Bp + co + tl.where(bmask, 0, Cout))
            bias_term = tl.where(bmask, b, 0.0)
            bias_term = tl.broadcast_to(bias_term, (TH, TW, BLOCK_COUT))
            acc += bias_term
        else:
            kh_t = (kterm - 1) // K
            kw_t = (kterm - 1) % K
            cin_ = cin
            co = cout
            in_h = out_h - (kh_t - 1) - Ph
            in_w = out_w - (kw_t - 1) - Pw
            valid_in = (cin_ % S == 0)
            in_h_div = tl.where(valid_in, (in_h // S), 0)
            in_w_div = tl.where(valid_in, (in_w // S), 0)
            valid = valid_in & (in_h_div >= 0) & (in_h_div < Hin) & (in_w_div >= 0) & (in_w_div < Win)

            # x[b, cin_, in_h_div, in_w_div] : (TH, TW, Cin)
            xptr = Xp + cin_[None, None, :] * (Hin * Win) + in_h_div[:, None, None] * Win + in_w_div[:, None, None]
            xmask = valid[:, :, None]
            xv = tl.load(xptr, mask=xmask, other=0.0)
            # w[co, cin_, kh_t, kw_t] : (Cout, Cin, 1, 1) -> broadcast (1, Cin, BLOCK_COUT)
            wptr = Wp + co[None, None, :] * (Cin * K * K) + cin_[None, :, None] * (K * K) + (kh_t * K + kw_t)
            wmask = (cin_ >= 0)[None, :, None]
            wv = tl.load(wptr, mask=wmask, other=0.0)
            acc += xv * wv[None, :, :]

    # output[b, co, oh, ow]
    optr = Op + co[None, None, :] * (Hout * Wout) + out_h[:, None, None] * Wout + out_w[:, None, None]
    omask = (out_h < Hout)[:, None, None] & (out_w < Wout)[:, None, None]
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
        if isinstance(k, (tuple, list)):
            kh, kw = k
        else:
            kh = kw = k
        s = conv.stride
        if isinstance(s, (tuple, list)):
            sh, sw = s
        else:
            sh = sw = s
        p = conv.padding
        if isinstance(p, (tuple, list)):
            ph, pw = p
        else:
            ph = pw = p
        op = conv.output_padding
        if isinstance(op, (tuple, list)):
            oph, opw = op
        else:
            oph = opw = op
        has_bias = conv.bias is not None
        if not has_bias:
            bias = torch.zeros(Cout, dtype=x.dtype, device=x.device)
        else:
            bias = conv.bias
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
            B, Cin, Cout,
            Hin, Win,
            kh, kw,
            sh, sw,
            ph, pw,
            Hout, Wout,
            TH=TH, TW=TW,
            BLOCK_COUT=BC,
            num_warps=8,
        )
        return out
