import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(x_ptr, y_ptr,
                    W, H, Wp, Hp,
                    pad_l, pad_t, C, eps,
                    BC: tl.constexpr, BW: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hp = tl.program_id(2)

    xh = hp - pad_t
    inh = (xh >= 0) & (xh < H)
    xp = tl.arange(0, BW)
    wmask = xp < W
    cmask = c < C

    # row of channel c in the original image (valid only when inh)
    rb = x_ptr + (b * C + c) * (H * W) + xh * W

    xv = tl.load(rb + xp, mask=(wmask & cmask) | (inh & cmask), other=0.0)
    # padded-frame LN over (source pixels) of channel c
    mu = tl.sum(xv) / W
    var = tl.sum(xv * xv) / W - mu * mu
    rstd = tl.math.rsqrt(var + eps)
    yn = (xv - mu) * rstd

    # output row of channel c in the padded image (width Wp)
    ob = y_ptr + (b * C + c) * (Wp * Hp) + hp * Wp
    tl.store(ob + xp, yn.to(y_ptr.dtype.element_ty), mask=(xp < Wp) & cmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-05

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.padding
        Wp = W + pad_l + pad_r
        Hp = H + pad_t + pad_b
        y = torch.zeros((B, C, Wp, Hp), dtype=x.dtype, device=x.device)
        BC = triton.next_power_of_2(C)
        BW = triton.next_power_of_2(Wp)
        grid = (B, BC, Hp)
        _zpad_ln_kernel[grid](x, y, W, H, Wp, Hp, pad_l, pad_t, C, self.eps,
                              BC=BC, BW=BW)
        return y
