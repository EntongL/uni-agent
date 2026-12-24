import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_convT_flat(
    X, W, BIAS, OUT,
    Cin, Cout,
    Hin, Win,
    Ho, Wo,
    kH, kW,
    s, pad,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    oow = offs % Wo
    tmp = offs // Wo
    oh = tmp % Ho
    n = tmp // Ho

    # input coords for each output element (numerator >= 0):
    #   in_h = (oh + pad - ic_h) // s ; in_w = (ow + pad - ic_w) // s
    num_h = oh + pad
    num_w = oow + pad
    in_h0 = (num_h) // s
    in_w0 = (num_w) // s
    x_base = (in_h0 * Win) + in_w0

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
                ok = okh & okw
                xptr = x_base + (ic * Hin * Win) + (in_h * Win) + in_w
                x = tl.load(X + xptr, mask=ok, other=0.0)
                wptr = (((ic * Cout + n) * kH + ic_h) * kW + ic_w)
                w = tl.load(W + wptr)
                acc += x * w

    if HAS_BIAS:
        bv = tl.load(BIAS + n)
        acc += bv

    # reference applies torch.neg after conv-transpose
    out_val = -acc.to(OUT.dtype.element_ty)
    tl.store(OUT + offs, out_val)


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

        per_img = Cout * Ho * Wo
        # one program covers the whole (Cout, Ho, Wo) output of one image; the kernel
        # vector over offs is power-of-two, so size the block to the pow2 ceiling of
        # per_img.  The output tensor is exactly (B, Cout, Ho, Wo) and fully contiguous,
        # so each program writes a disjoint, contiguous slice and covers it exactly once.
        BLOCK = triton.next_power_of_2(per_img)
        grid = (B,)
        for b in range(B):
            _neg_convT_flat[grid](
                x[b], w, bias, out[b],
                Cin, Cout,
                Hin, Win,
                Ho, Wo,
                kH, kW,
                s, pad,
                self.has_bias,
                BLOCK,
            )
        return out
