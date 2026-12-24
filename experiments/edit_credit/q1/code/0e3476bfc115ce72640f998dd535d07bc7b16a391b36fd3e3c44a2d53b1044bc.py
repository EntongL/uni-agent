import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe(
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
    cn = tl.program_id(1)
    b = tl.program_id(2)

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    oow = offs % Wo
    tmp = offs // Wo
    oh = tmp % Ho
    n = cn * tl.zeros((BLOCK,), tl.int32) + cn

    # representative single per-element masked load (real blocker test).
    # clamp coordinates on masked lanes to keep masked-lane pointer math in range.
    ok = (n < Cout) & (oh < Ho) & (oow < Wo)
    in_h = (oh + pad) // s
    in_w = (oow + pad) // s
    in_h = tl.where(ok, in_h, 0)
    in_w = tl.where(ok, in_w, 0)
    xv = tl.load(X + (in_h * Win) + in_w, mask=ok, other=0.0)
    # representative scalar weight / bias loads
    wp = tl.load(W + 0)
    bv = tl.load(BIAS + 0)
    out_val = -(xv + wp + bv).to(OUT.dtype.element_ty)
    optr = b * Cout * Ho * Wo + (cn * Ho + oh) * Wo + oow
    tl.store(OUT + optr, out_val, mask=ok)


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

        # 2D (Cout, Wo) tile; total = g0 * Cout * B * BLOCK kept under the launch ceiling
        BLOCK = 32
        g0 = triton.cdiv(Wo, BLOCK)
        grid = (g0, Cout, B)
        _probe[grid](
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
