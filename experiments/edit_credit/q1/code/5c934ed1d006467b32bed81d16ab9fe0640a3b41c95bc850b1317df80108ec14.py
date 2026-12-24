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
    BLOCK_OH: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    pid_oh = tl.program_id(0)
    pid_ow = tl.program_id(1)
    pid_co = tl.program_id(2)
    pid_b = tl.program_id(3)

    oh = pid_oh * BLOCK_OH + tl.arange(0, BLOCK_OH)
    ow = pid_ow * BLOCK_OW + tl.arange(0, BLOCK_OW)
    ohm = oh < Hout
    owm = ow < Wout
    omask = ohm[:, None] & owm[None, :]

    for ci in tl.range(0, C_in):
        for ki in tl.range(0, Kh):
            for kj in tl.range(0, Kw):
                oi = oh - (Kw - 1 - kj) * sw
                oj = ow - (Kh - 1 - ki) * sw
                valid = (oi >= 0) & (oi < Hout) & (oj >= 0) & (oj < Wout)
                for hi in tl.range(0, H):
                    for wj in tl.range(0, W):
                        xval = tl.load(x_ptr + (((pid_b * C_in + ci) * H) + hi) * W + wj)
                        wval = tl.load(w_ptr + ((pid_co * C_in + ci) * Kh + ki) * Kw + kj)
                        prod = wval * xval
                        tl.store(y_ptr + (((pid_b * C_out + pid_co) * Hout) + oi) * Wout + oj,
                                 prod, mask=omask & valid)

    if HAS_BIAS:
        bval = tl.load(b_ptr + pid_co)
        tl.store(y_ptr + (((pid_b * C_out + pid_co) * Hout) + oh) * Wout + ow,
                 bval, mask=omask)

    # fold in the negative: read back and negate the tile
    cur = tl.load(y_ptr + (((pid_b * C_out + pid_co) * Hout) + oh) * Wout + ow,
                  mask=omask, other=0.0)
    tl.store(y_ptr + (((pid_b * C_out + pid_co) * Hout) + oh) * Wout + ow,
             -cur, mask=omask)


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

        BLOCK_OH = 4
        BLOCK_OW = 4
        grid = (triton.cdiv(Hout, BLOCK_OH), triton.cdiv(Wout, BLOCK_OW), C_out, B)
        _convT_neg_kernel[grid](
            x, w, b, y,
            H, W, Hout, Wout,
            C_in, C_out, Kh, Kw,
            sh, sw, ph, pw,
            self.has_bias,
            BLOCK_OH=BLOCK_OH, BLOCK_OW=BLOCK_OW,
        )
        return y
