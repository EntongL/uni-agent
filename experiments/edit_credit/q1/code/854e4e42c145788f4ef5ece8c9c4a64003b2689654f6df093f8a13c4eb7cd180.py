import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    X, W, BIAS, OUT,
    xh, xw, C, Hp, Wp,
    ph_top, pw_left, eps,
    NPLANE,
    BLOCK_C: tl.constexpr,
):
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    zeros = tl.full(0.0, BLOCK_C)

    for t in range(tl.program_id(0), NPLANE, tl.num_programs(0)):
        b = t // (xh * Wp)
        r = t - b * (xh * Wp)
        hp = r // Wp
        wp = r - hp * Wp
        h0 = hp - ph_top
        w0 = wp - pw_left
        valid = (h0 >= 0) & (h0 < xh) & (w0 >= 0) & (w0 < xw)

        in_ptr = X + b * (C * xh * xw) + offs_c * (xh * xw) + h0 * xw + w0
        val = tl.load(in_ptr, mask=valid & cmask, other=0.0)

        m = tl.sum(val) / C
        dv = val - m
        var = tl.sum(dv * dv) / C
        rstd = 1.0 / tl.sqrt(var + eps)

        w_c = tl.load(W + offs_c, mask=cmask, other=1.0)
        b_c = tl.load(BIAS + offs_c, mask=cmask, other=0.0)
        res = (val - m) * rstd * w_c + b_c
        res = tl.where(valid & cmask, res, zeros)

        out_ptr = OUT + b * (C * Hp * Wp) + offs_c * (Hp * Wp) + h0 * Wp + w0
        tl.store(out_ptr, res, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-5
        self.register_buffer("weight", torch.ones(num_channels))
        self.register_buffer("bias", torch.zeros(num_channels))

    def forward(self, x):
        b, C, xh, xw = x.shape
        pw_left, pw_right, ph_top, ph_bottom = self.padding
        Hp = xh + ph_top + ph_bottom
        Wp = xw + pw_left + pw_right

        OUT = torch.empty((b, C, Hp, Wp), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        NPLANE = b * xh * Wp
        grid = (256,)
        _zeropad_ln_kernel[grid](
            x, self.weight, self.bias, OUT,
            xh, xw, C, Hp, Wp,
            ph_top, pw_left, self.eps,
            NPLANE,
            BLOCK_C=BLOCK_C,
        )
        return OUT


def get_inputs():
    batch_size = 16
    height, width = 32, 32
    num_channels = 3
    x = torch.randn(batch_size, num_channels, height, width)
    return [x]


def get_init_inputs():
    return [3, (1, 2, 1, 2)]
