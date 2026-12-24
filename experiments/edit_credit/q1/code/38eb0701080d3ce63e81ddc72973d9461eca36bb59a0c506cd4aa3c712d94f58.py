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
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
    KHC: tl.constexpr, KWC: tl.constexpr,
    BCC: tl.constexpr,
):
    # 2D output tile [BLOCK_H, BLOCK_W]; each program owns one (b, co) slice.
    r = tl.arange(0, BLOCK_H)
    c = tl.arange(0, BLOCK_W)

    bci = tl.program_id(0)
    b = bci // C_out
    co = bci % C_out

    ybase = ((b * C_out + co) * Hout) * Wout
    xbase = (b * C_in) * H * W

    nph = tl.num_programs(1)
    for h0 in tl.range(tl.program_id(1), Hout, nph):
        for w0 in tl.range(tl.program_id(2), Wout, Wout // BLOCK_W):
            oh = h0 + r
            ow = w0 + c
            pm = (oh[:, None] < Hout) & (ow[None, :] < Wout)
            acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
            for ci in tl.range(0, C_in):
                for ki in tl.range(0, KHC):
                    hi = (oh + ph - ki) // sh
                    hok = ((oh + ph - ki) % sh) == 0
                    for kj in tl.range(0, KWC):
                        wj = (ow + pw - kj) // sw
                        wok = ((ow + pw - kj) % sw) == 0
                        m = ((hi[:, None] >= 0) & (hi[:, None] < H)
                             & (wj[None, :] >= 0) & (wj[None, :] < W)
                             & hok[:, None] & wok[None, :])
                        wv = tl.load(w_ptr + ((co * C_in + ci) * Kh + ki) * Kw + kj)
                        xv = tl.load(x_ptr + xbase + (ci * H + hi[:, None]) * W + wj[None, :],
                                    mask=m, other=0.0)
                        acc += xv * wv
            if HAS_BIAS:
                acc += tl.load(b_ptr + co)
            tl.store(y_ptr + ybase + oh[:, None] * Wout + ow[None, :], -acc, mask=pm)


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

        y = torch.empty((B, C_out, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        nph = Hout // BLOCK_H
        grid = (B * C_out, nph, Wout // BLOCK_W)
        _convT_neg_kernel[grid](
            x, w, b, y,
            H, W, Hout, Wout,
            C_in, C_out, Kh, Kw,
            sh, sw, ph, pw,
            self.has_bias,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            KHC=Kh, KWC=Kw, BCC=C_in,
        )
        return y
