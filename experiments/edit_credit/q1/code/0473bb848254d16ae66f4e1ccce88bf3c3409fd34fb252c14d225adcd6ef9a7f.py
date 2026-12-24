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

    # full padded image coords
    pw = tl.arange(0, BW)
    ph = tl.arange(0, BH)
    co = tl.arange(0, BC)

    xw = pw - pad_l
    xh = ph - pad_t
    inw = (xw >= 0) & (xw < W)        # (BW)
    inh = (xh >= 0) & (xh < H)        # (BH)
    inw3 = inw[:, None, None]
    inh3 = inh[None, :, None]

    base = x_ptr + b * C * H * W
    vals = tl.load(base + co[None, None, :] * (H * W)
                   + xh[None, :, None] * W
                   + xw[:, None, None],
                   mask=inw3 & inh3, other=0.0)
    # vals: (BW, BH, BC) padded frame flattened (BW*BH, BC)

    vals_c = tl.reshape(vals, (BW * BH, BC))
    mean = tl.sum(vals_c, 1) / C
    diff = vals_c - mean[:, None]
    var = tl.sum(diff * diff, 1) / C
    rstd = tl.rsqrt(var + eps)
    yv = diff * rstd[:, None]  # (BW*BH, BC)

    yb = y_ptr + b * C * Wp * Hp
    tl.store(yb + co[None, :] * (Wp * Hp)
             + ph[None, :] * Wp
             + pw[:, None],
             yv,
             mask=tl.full((BW, BH), True, tl.int1))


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
