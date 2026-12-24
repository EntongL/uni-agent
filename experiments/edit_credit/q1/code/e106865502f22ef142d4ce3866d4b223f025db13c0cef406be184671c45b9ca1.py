import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_cumsum_bias_kernel(xp, wp, bp, op, No, Cin, Hh, Ww, HIN, WIN, KH, KW,
                              HINP, WINP, HINM, WINM, BLK: tl.constexpr):
    b = tl.program_id(0)
    n = tl.program_id(1)
    acc = tl.zeros((HINP, WINP), dtype=xp.dtype.element_ty)
    for cin in tl.range(0, Cin):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                oh = tl.arange(0, HINP) + 2 * 0 + kh - 1
                ow = tl.arange(0, WINP) + 2 * 0 + kw - 1
                ok = (oh >= 0) & (oh < Hh) & (ow >= 0) & (ow < Ww)
                xv = tl.load(xp + (b * Cin + cin) * Hh * Ww + oh[:, None] * Ww + ow[None, :],
                             mask=ok[:, None] & ok[None, :], other=0.0)
                wv = tl.load(wp + (n * Cin + cin) * KH * KW + kh * KW + kw)
                acc += xv * wv
    bv = tl.load(bp + n)
    acc = acc + bv
    out = tl.cumsum(acc, 0)
    om = (tl.arange(0, HINP) < HINM) & (tl.arange(0, WINP) < WINM)
    tl.store(op + (b * (n * HIN + tl.arange(0, HINP)) * WIN + tl.arange(0, WINP)[None, :],
             out, mask=om[:, None] & om[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, Cin, H, W = x.shape
        K = int(self.conv_transpose.kernel_size[0])
        st = int(self.conv_transpose.stride[0])
        pd = int(self.conv_transpose.padding[0])
        opd = int(self.conv_transpose.output_padding[0])
        HIN = (H - 1) * st + 2 * pd - K + 1 + opd
        WIN = (W - 1) * st + 2 * pd - K + 1 + opd
        No = self.conv_transpose.out_channels
        WP = self.conv_transpose.weight.data.contiguous()
        BP = self.conv_transpose.bias.reshape(-1).contiguous()
        y = torch.empty((B, No, HIN, WIN), device=x.device, dtype=x.dtype)
        _convT_cumsum_bias_kernel[(B, No)](
            x, WP, BP, y, No, Cin, H, W, HIN, WIN, K, K,
            triton.next_power_of_2(HIN), triton.next_power_of_2(WIN), HIN, WIN, BLK=16)
        return y


def get_inputs():
    return [torch.randn(128, 3, 32, 32)]


def get_init_inputs():
    return [3, 16, 3, 2, 1, 1, (16, 1, 1)]
