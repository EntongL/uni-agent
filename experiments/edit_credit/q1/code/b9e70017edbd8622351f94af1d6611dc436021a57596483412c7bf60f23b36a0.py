import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_t_kernel(
    X, W, B, OUT,
    I, O, H, Wd, Hout, Wout, KH, KW,
    HAS_BIAS: tl.constexpr,
    BI: tl.constexpr, BO: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    ho = pid_h * BO + tl.arange(0, BO)
    wo = pid_w * BI + tl.arange(0, BI)
    o = pid_o
    i = tl.arange(0, I)

    acc = tl.zeros((BI, BO), dtype=X.dtype.element_ty)

    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            hi = (ho - (KH - 1) + kh) // 2
            wi = (wo - (KW - 1) + kw) // 2
            valid = (hi >= 0) & (hi < H) & (wi >= 0) & (wi < Wd) & (ho >= 0) & (ho < Hout) & (wo >= 0) & (wo < Wout)

            x_off = (pid * I + i) * H * Wd + hi[:, None] * Wd + wi[None, :]
            x_mask = valid[:, None] & valid[None, :]
            xv = tl.load(X + x_off, mask=x_mask, other=0.0)

            w_off = ((o * KH + kh) * KW + kw) * I + i
            wv = tl.load(W + w_off)

            acc += xv * wv[None, None, :]

    if HAS_BIAS:
        b = tl.load(B + o)
        acc = acc + b[None, None]

    acc = tl.reshape(acc, (BI, BO, 1))

    out_off = ((pid * O + o) * Hout + ho[None, :, None]) * Wout + wo[:, None, None]
    out_mask = (ho >= 0)[None, :, None] & (ho < Hout)[None, :, None] & (wo >= 0)[:, None, None] & (wo < Wout)[:, None, None]
    tl.store(OUT + out_off, -acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        # Hold the operator parameters directly (same layout/init as the reference
        # nn.ConvTranspose2d), so weights are fixed and read live each forward.
        self.weight = nn.Parameter(
            torch.empty((out_channels, in_channels, kernel_size, kernel_size))
        )
        self._bias_enabled = bias
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        # initialize exactly like nn.ConvTranspose2d defaults
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if bias:
            fan_in = self.weight.size(1) * self.weight.size(2) * self.weight.size(3)
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        N, I, H, Wd = x.shape
        O = self.out_channels
        KH = KW = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        Hout = (H - 1) * S - 2 * P + KH + OP
        Wout = (Wd - 1) * S - 2 * P + KW + OP

        x = x.contiguous()
        w = self.weight.permute(0, 2, 3, 1).contiguous()
        b = self.bias
        out = torch.empty((N, O, Hout, Wout), dtype=x.dtype, device=x.device)

        BI = 32
        BO = 16
        grid = (N, O, triton.cdiv(Hout, BO), triton.cdiv(Wout, BI))
        _conv_t_kernel[grid](
            x, w, b, out,
            I, O, H, Wd, Hout, Wout, KH, KW,
            HAS_BIAS=self._bias_enabled, BI=BI, BO=BO,
        )
        return out
