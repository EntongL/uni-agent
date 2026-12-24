import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    X, W, BIAS, OUT,
    C, xh, xw,
    pw_left, ph_top, Hp, Wp,
    eps,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    hp = tl.program_id(1)
    wp = tl.program_id(2)

    h0 = hp - ph_top
    w0 = wp - pw_left
    valid = (h0 >= 0) & (h0 < xh) & (w0 >= 0) & (w0 < xw)

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C
    valid_bc = valid & c_mask

    in_base = X + b * (C * xh * xw) + h0 * xw + w0
    in_ptr = in_base + offs_c * (xh * xw)
    val = tl.load(in_ptr, mask=valid_bc, other=0.0)

    m = tl.sum(val, 0) / C
    dv = val - m
    var = tl.sum(dv * dv, 0) / C

    rstd = 1.0 / tl.sqrt(var + eps)
    normed = (val - m) * rstd

    w_c = tl.load(W + offs_c, mask=c_mask, other=1.0)
    b_c = tl.load(BIAS + offs_c, mask=c_mask, other=0.0)
    normed = normed * w_c + b_c
    normed = tl.where(valid_bc, normed, 0.0)

    out_base = OUT + b * (C * Hp * Wp) + hp * Wp + wp
    out_ptr = out_base + offs_c * (Hp * Wp)
    tl.store(out_ptr, normed, mask=c_mask)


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
        grid = (b, Hp, Wp)
        _zeropad_ln_kernel[grid](
            x, self.weight, self.bias, OUT,
            C, xh, xw,
            pw_left, ph_top, Hp, Wp,
            self.eps,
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
