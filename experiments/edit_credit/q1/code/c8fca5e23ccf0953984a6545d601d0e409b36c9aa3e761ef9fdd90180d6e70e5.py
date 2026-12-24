import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_meanvar_kernel(
    X, MEAN, VAR,
    xh, xw,
    ph_top, pw_left,
    C, Hp, Wp,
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
    cm = c_mask.to(tl.int1)

    base = X + b * (C * xh * xw) + h0 * xw + w0
    ptr = base + offs_c * (xh * xw)
    val = tl.load(ptr, mask=valid & c_mask, other=0.0)

    m = tl.sum(val, 0) / C
    dv = tl.where(cm, val - m, 0.0)
    var = tl.sum(dv * dv, 0) / C

    idx = b * Hp * Wp + hp * Wp + wp
    tl.store(MEAN + idx, m)
    tl.store(VAR + idx, var)


@triton.jit
def _ln_apply_kernel(
    X, MEAN, VAR, W, BIAS, OUT,
    xh, xw,
    ph_top, pw_left,
    C, Hp, Wp,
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

    base = X + b * (C * xh * xw) + h0 * xw + w0
    ptr = base + offs_c * (xh * xw)
    val = tl.load(ptr, mask=valid & c_mask, other=0.0)

    idx = b * Hp * Wp + hp * Wp + wp
    m = tl.load(MEAN + idx)
    var = tl.load(VAR + idx)

    rstd = 1.0 / tl.sqrt(var + eps)
    normed = (val - m) * rstd

    w_c = tl.load(W + offs_c, mask=c_mask, other=1.0)
    b_c = tl.load(BIAS + offs_c, mask=c_mask, other=0.0)
    normed = normed * w_c + b_c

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
        # nn.ZeroPad2d padding tuple is (left, right, top, bottom)
        pw_left, pw_right, ph_top, ph_bottom = self.padding
        Hp = xh + ph_top + ph_bottom
        Wp = xw + pw_left + pw_right

        MEAN = torch.empty((b, Hp, Wp), device=x.device, dtype=x.dtype)
        VAR = torch.empty((b, Hp, Wp), device=x.device, dtype=x.dtype)
        OUT = torch.empty((b, C, Hp, Wp), device=x.device, dtype=x.dtype)

        grid = (b, Hp, Wp)
        BLOCK_C = max(16, triton.next_power_of_2(C))

        _ln_meanvar_kernel[grid](
            x, MEAN, VAR,
            xh, xw, ph_top, pw_left,
            C, Hp, Wp,
            BLOCK_C=BLOCK_C,
        )
        _ln_apply_kernel[grid](
            x, MEAN, VAR, self.weight, self.bias, OUT,
            xh, xw, ph_top, pw_left,
            C, Hp, Wp,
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
