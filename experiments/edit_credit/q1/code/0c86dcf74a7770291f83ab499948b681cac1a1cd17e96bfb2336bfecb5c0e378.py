import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct_conv_scalar_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                           in_c, in_h, in_w, out_h, out_w,
                           KH, KW, SH, SW, PH, PW):
    om = tl.program_id(0)
    on = tl.program_id(1)
    oc = tl.program_id(2)
    b = tl.program_id(3)

    acc = tl.load(b_ptr + oc)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            omk = om + (kh - PH)
            onk = on + (kw - PW)
            if omk >= 0 and onk >= 0:
                r = omk % SH
                q = onk % SW
                if r == 0 and q == 0:
                    im = omk // SH
                    in_ = onk // SW
                    if im < in_h and in_ < in_w:
                        for ic in range(in_c):
                            xoff = ((b * in_c + ic) * in_h + im) * in_w + in_
                            woff = ((oc * KH + kh) * KW + kw) * in_c + ic
                            acc += tl.load(x_ptr + xoff) * tl.load(w_ptr + woff)
    ooff = ((b * out_h + om) * out_w + on) * in_c + oc
    tl.store(out_ptr + ooff, -acc)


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
        out_c = self.out_c
        out_h = (H - 1) * self.SH - 2 * self.PH + self.KH + self.OH
        out_w = (W - 1) * self.SW - 2 * self.PW + self.KW + self.OW

        x_flat = x.reshape(B, in_c, H, W)
        w_flat = self.conv_transpose.weight.permute(0, 2, 3, 1).contiguous()
        if self.conv_transpose.bias is not None:
            b_flat = self.conv_transpose.bias
        else:
            b_flat = x.new_zeros(out_c)

        out_flat = torch.empty(B, out_h, out_w, out_c, dtype=x.dtype,
                               device=x.device)

        grid = (out_h, out_w, out_c, B)
        _ct_conv_scalar_kernel[grid](
            x_flat, w_flat, b_flat, out_flat,
            in_c, H, W, out_h, out_w,
            self.KH, self.KW, self.SH, self.SW, self.PH, self.PW)
        return out_flat.permute(0, 3, 1, 2).contiguous()
