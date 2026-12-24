import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_neg_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    H, W, Hout, Wout,
    C_in, C_out, Kh, Kw,
    sh, sw, ph, pw,
    HAS_BIAS: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid_hh = tl.program_id(0)
    pid_hw = tl.program_id(1)
    pid_bci = tl.program_id(2)
    b = pid_bci // C_in
    ci = pid_bci % C_in
    hh = pid_hh
    hw = pid_hw

    co = tl.arange(0, BLOCK_CO)
    com = co < C_out

    for ki in tl.range(0, Kh):
        hi = hh * sh - ph + ki
        xval = tl.load(x_ptr + (((b * C_in + ci) * H) + hi) * W + hw)
        for kj in tl.range(0, Kw):
            wj = hw * sw - pw + kj
            widx = ((co * C_in + ci) * Kh + ki) * Kw + kj
            wval = tl.load(w_ptr + widx, mask=com, other=0.0)
            oi = hh * sh - ph + ki
            oj = hw * sw - pw + kj
            tl.store(y_ptr + (((b * C_out + co) * Hout) + oi) * Wout + oj,
                     xval * wval, mask=com)

    if HAS_BIAS:
        for oj0 in tl.range(0, C_out, BLOCK_CO):
            co = oj0 + tl.arange(0, BLOCK_CO)
            m = co < C_out
            bval = tl.load(b_ptr + co, mask=m, other=0.0)
            tl.store(y_ptr + (((b * C_out + co) * Hout) + hh) * Wout + hw,
                     bval, mask=m)

    for oj0 in tl.range(0, C_out, BLOCK_CO):
        co = oj0 + tl.arange(0, BLOCK_CO)
        m = co < C_out
        cur = tl.load(y_ptr + (((b * C_out + co) * Hout) + hh) * Wout + hw,
                      mask=m, other=0.0)
        tl.store(y_ptr + (((b * C_out + co) * Hout) + hh) * Wout + hw,
                 -cur, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
            bias=bias,
        )
        self.C_in = in_channels
        self.C_out = out_channels
        self.Kh = kernel_size
        self.Kw = kernel_size
        self.sh = stride
        self.sw = stride
        self.ph = padding
        self.pw = padding
        self.has_bias = bias

    def forward(self, x):
        B, C_in, H, W = x.shape
        C_out = self.C_out
        Kh, Kw = self.Kh, self.Kw
        sh, sw = self.sh, self.sw
        ph, pw = self.ph, self.pw

        Hout = (H - 1) * sh - 2 * ph + Kh
        Wout = (W - 1) * sw - 2 * pw + Kw

        w = self.conv_transpose.weight.detach().contiguous()
        if self.has_bias:
            b = self.conv_transpose.bias.detach().contiguous()
        else:
            b = x.new_zeros(1)

        y = torch.zeros((B, C_out, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_CO = 32
        grid = (H, W, B * C_in)
        _convT_neg_kernel[grid](
            x, w, b, y,
            H, W, Hout, Wout,
            C_in, C_out, Kh, Kw,
            sh, sw, ph, pw,
            self.has_bias,
            BLOCK_CO=BLOCK_CO,
        )
        return y
