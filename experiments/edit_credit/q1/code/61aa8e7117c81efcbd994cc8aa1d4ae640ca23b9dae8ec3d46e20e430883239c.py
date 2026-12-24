import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(x_ptr, y_ptr,
                   W, H, Wp, Hp,
                   pad_l, pad_t,
                   B, C, eps,
                   BLK_W: tl.constexpr, BLK_H: tl.constexpr, BLK_C: tl.constexpr):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_bh = tl.program_id(2)
    b = pid_bh // H
    h = pid_bh % H

    wo = tl.arange(0, BLK_W)
    ho = tl.arange(0, BLK_H)
    co = tl.arange(0, BLK_C)

    # padded output spatial coords
    yw = pid_w * BLK_W + wo
    yh = pid_h * BLK_H + ho

    # corresponding source coords in x
    xw = yw - pad_l
    xh = yh - pad_t
    inw = (xw >= 0) & (xw < W)
    inh = (xh >= 0) & (xh < H)
    inxy = inw[:, None] & inh[None, :]  # (BLK_W, BLK_H)

    base = x_ptr + b * C * H * W
    vals = tl.load(base + co[None, None, :] * (H * W)
                   + xh[None, :, None] * W
                   + xw[:, None, None],
                   mask=inxy[None, :, :], other=0.0)
    # vals: (BLK_W, BLK_H, BLK_C)

    vals_c = tl.reshape(vals, (BLK_W * BLK_H, BLK_C))
    mean = tl.sum(vals_c, 1) / C
    diff = vals_c - mean[:, None]
    var = tl.sum(diff * diff, 1) / C
    rstd = tl.rsqrt(var + eps)
    yv = diff * rstd[:, None]  # normalized: (BLK_W*BLK_H, C)

    yw2 = yw[:, None]
    yh2 = yh[None, :]
    inxy2 = (yw2 < Wp) & (yh2 < Hp)

    yb = y_ptr + b * C * Wp * Hp
    tl.store(yb + co[None, :] * (Wp * Hp)
             + yh2 * Wp
             + yw2,
             yv,
             mask=inxy2[None, :])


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
        BLK_W = triton.next_power_of_2(1)
        BLK_H = triton.next_power_of_2(1)
        BLK_C = triton.next_power_of_2(C)
        grid = (triton.cdiv(Wp, BLK_W), triton.cdiv(Hp, BLK_H), B * H)
        _pad_ln_kernel[grid](x, y, W, H, Wp, Hp, pad_l, pad_t, B, C, self.eps,
                             BLK_W=BLK_W, BLK_H=BLK_H, BLK_C=BLK_C)
        return y
