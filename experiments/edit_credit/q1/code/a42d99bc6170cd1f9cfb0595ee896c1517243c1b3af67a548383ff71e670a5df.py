import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_convT_scatter(
    X, W, BIAS, OUT,
    Cin, Cout,
    Hin, Win,
    Ho, Wo,
    kH, kW,
    s, pad,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)

    # one contiguous tile of output rows for this image (flattened over [Cout, Ho, Wo])
    base = b * Cout * Ho * Wo
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < (Cout * Ho * Wo)

    oow = offs % Wo
    tmp = offs // Wo
    oh = tmp % Ho
    n = tmp // Ho

    # input coords for this output element:
    #   in_h = (oh + pad - ic_h) // s      (integer division; numerator >= 0)
    #   in_w = (ow + pad - ic_w) // s
    num_h = oh + pad
    num_w = oow + pad
    in_h0 = (num_h) // s
    in_w0 = (num_w) // s
    in_h0 = tl.where(in_range, in_h0, 0)
    in_w0 = tl.where(in_range, in_w0, 0)

    # input element index: in[b,ic,ih,iw]
    x_lin = (in_h0 * Win) + in_w0
    x_base = ((b * Cin) * Hin + in_h0) * Win + in_w0
    x_base = tl.where(in_range, x_base, 0)

    acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for ic in range(Cin):
        for ic_h in range(kH):
            nh = (num_h - ic_h) // s
            dh = (num_h - ic_h) - nh * s
            in_h = in_h0 - ic_h
            okh = (dh == 0) & (in_h >= 0) & (in_h < Hin)
            for ic_w in range(kW):
                nw = (num_w - ic_w) // s
                dw = (num_w - ic_w) - nw * s
                in_w = in_w0 - ic_w
                okw = (dw == 0) & (in_w >= 0) & (in_w < Win)
                ok = in_range & okh & okw
                xptr = x_base + (ic * Hin * Win) + (in_h * Win) + in_w
                x = tl.load(X + xptr, mask=ok, other=0.0)
                wptr = (((ic * Cout + n) * kH + ic_h) * kW + ic_w)
                w = tl.load(W + wptr, mask=in_range, other=0.0)
                acc += x * w

    if HAS_BIAS:
        bptr = n
        bv = tl.load(BIAS + bptr, mask=in_range, other=0.0)
        acc += bv

    # reference applies torch.neg after conv-transpose
    out_val = -acc.to(OUT.dtype.element_ty)
    optr = base + offs
    tl.store(OUT + optr, out_val, mask=in_range)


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
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias

    def forward(self, x):
        B, Cin, Hin, Win = x.shape
        Cout = self.out_channels
        kH = self.kernel_size
        kW = self.kernel_size
        s = self.stride
        pad = self.padding
        o_pad = self.output_padding

        Ho = (Hin - 1) * s - 2 * pad + kH + o_pad
        Wo = (Win - 1) * s - 2 * pad + kW + o_pad

        out = torch.empty((B, Cout, Ho, Wo), device=x.device, dtype=x.dtype)

        w = self.conv_transpose.weight.contiguous()
        bias = self.conv_transpose.bias
        if bias is None:
            bias = torch.zeros(Cout, device=x.device, dtype=x.dtype)
        bias = bias.contiguous()
        x = x.contiguous()

        BLOCK = 256
        per_img = Cout * Ho * Wo
        g0 = triton.cdiv(per_img, BLOCK)
        grid = (g0, B)
        _neg_convT_scatter[grid](
            x, w, bias, out,
            Cin, Cout,
            Hin, Win,
            Ho, Wo,
            kH, kW,
            s, pad,
            self.has_bias,
            BLOCK,
        )
        return out
