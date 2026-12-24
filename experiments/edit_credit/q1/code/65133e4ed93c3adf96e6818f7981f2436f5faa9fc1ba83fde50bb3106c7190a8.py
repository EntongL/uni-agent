import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct_conv_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    B, M, in_c, in_h, in_w, out_h, out_w,
                    KH, KW,
                    SH, SW, PH, PW,
                    BM: tl.constexpr, BN: tl.constexpr,
                    KHI: tl.constexpr, KWI: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    m0 = pid_m * BM
    n0 = pid_n * BN

    om = m0 + tl.arange(0, BM)
    on = n0 + tl.arange(0, BN)
    om_mask = om < out_h
    on_mask = on < out_w

    bias = tl.load(b_ptr + om)
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    acc += tl.reshape(bias, (BM, 1))

    for kh in tl.static_range(KHI):
        for kw in tl.static_range(KWI):
            im = (om + (kh - PH)) // SH
            in_ = (on + (kw - PW)) // SW
            r = (om + (kh - PH)) % SH
            q = (on + (kw - PW)) % SW
            valid = (r == 0) & (q == 0) & (im >= 0) & (in_ >= 0) & \
                    (im < in_h) & (in_ < in_w) & om_mask & on_mask
            for ic in range(in_c):
                # xval: vector over N -> reduce to scalar via sum (mask zeroes invalid)
                xval = tl.load(
                    x_ptr + pid_b * in_c * in_h * in_w + ic * in_h * in_w +
                    tl.where(valid, im * in_w + in_, 0),
                    mask=valid)
                xs = tl.sum(xval)
                # wval: vector over M -> broadcast as (BM, 1)
                wval = tl.load(w_ptr + om * KH * KW * in_c + kh * KW * in_c +
                               kw * in_c + ic)
                acc += xs * wval[:, None]

    optr = out_ptr + pid_b * out_h * out_w + om[:, None] * out_w + on[None, :]
    tl.store(optr, -acc, mask=om_mask[:, None] & on_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 padding, output_padding, bias):
        super().__init__()
        self.in_c = in_channels
        self.out_c = out_channels
        self.KH = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.KW = kernel_size if isinstance(kernel_size, int) else kernel_size[1]
        self.SH = stride if isinstance(stride, int) else stride[0]
        self.SW = stride if isinstance(stride, int) else stride[1]
        self.PH = padding if isinstance(padding, int) else padding[0]
        self.PW = padding if isinstance(padding, int) else padding[1]
        self.OH = output_padding if isinstance(output_padding, int) else output_padding[0]
        self.OW = output_padding if isinstance(output_padding, int) else output_padding[1]
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
            bias=bias)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        in_c = self.in_c
        in_h = H
        in_w = W
        out_h = (H - 1) * self.SH - 2 * self.PH + self.KH + self.OH
        out_w = (W - 1) * self.SW - 2 * self.PW + self.KW + self.OW

        x_n = x.permute(0, 2, 3, 1).contiguous()
        w_n = self.conv_transpose.weight.permute(0, 2, 3, 1).contiguous()
        if self.conv_transpose.bias is not None:
            b_n = self.conv_transpose.bias
        else:
            b_n = x.new_zeros(self.out_c)

        out_nhwc = torch.empty((B, out_h, out_w, self.out_c),
                               dtype=x.dtype, device=x.device)

        BM = 16
        BN = 32
        grid = (triton.cdiv(out_h, BM), triton.cdiv(self.out_c, BN), B)
        _ct_conv_kernel[grid](
            x_n, w_n, b_n, out_nhwc,
            B, self.out_c, in_c, in_h, in_w, out_h, out_w,
            self.KH, self.KW,
            self.SH, self.SW, self.PH, self.PW,
            BM=BM, BN=BN, KHI=self.KH, KWI=self.KW,
        )
        out = out_nhwc.permute(0, 3, 1, 2).contiguous()
        return out
