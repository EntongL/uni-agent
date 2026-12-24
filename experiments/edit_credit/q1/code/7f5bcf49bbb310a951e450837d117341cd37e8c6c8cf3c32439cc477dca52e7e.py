import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(x_ptr, y_ptr,
                   W, H, Wp, Hp,
                   pad_l, pad_t,
                   C, eps,
                   BW: tl.constexpr, BH: tl.constexpr, BC: tl.constexpr):
    b = tl.program_id(0)

    pw = tl.arange(0, BW)
    ph = tl.arange(0, BH)
    co = tl.arange(0, BC)

    xw = pw - pad_l
    xh = ph - pad_t
    inw = (xw >= 0) & (xw < W)        # (BW)
    inh = (xh >= 0) & (xh < H)        # (BH)

    base = x_ptr + b * C * H * W
    xmask = inw[:, None, None] & inh[None, :, None] & (co[None, None, :] < C)
    vals = tl.load(base + co[None, None, :] * (H * W)
                   + xh[None, :, None] * W
                   + xw[:, None, None],
                   mask=xmask, other=0.0)
    # vals: (BW, BH, BC) padded frame

    s = tl.sum(vals, 2)                       # (BW, BH)
    mean = s / C
    mean2 = mean[:, :, None]
    d = vals - mean2                          # (BW, BH, BC)
    var = tl.sum(d * d, 2) / C                # (BW, BH)
    rstd = tl.rsqrt(var + eps)
    rstd2 = rstd[:, :, None]
    yv = d * rstd2                            # (BW, BH, BC)

    yb = y_ptr + b * C * Wp * Hp
    tl.store(yb + co[None, None, :] * (Wp * Hp)
             + ph[None, :, None] * Wp
             + pw[:, None, None],
             yv,
             mask=(co[None, None, :] < C))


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
        y = torch.empty((B, C, Wp, Hp), dtype=x.dtype, device=x.device)
        BW = Wp
        BH = Hp
        BC = triton.next_power_of_2(C)
        grid = (B, Wp * Hp)
        _pad_ln_kernel[grid](x, y, W, H, Wp, Hp, pad_l, pad_t, C, self.eps,
                             BW=BW, BH=BH, BC=BC)
        return y
