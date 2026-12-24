import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(
    X, OUT, W, B,
    Hc, Wc, Hp, Wp,
    PL, PT,
    eps,
    C: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h = pid_h * BH + tl.arange(0, BH)   # output H index [BH]
    w = pid_w * BW + tl.arange(0, BW)   # output W index [BW]

    in_h = h - PT
    in_w = w - PL
    valid_h = (in_h >= 0) & (in_h < Hc)
    valid_w = (in_w >= 0) & (in_w < Wc)
    mask_hw = valid_h[:, None] & valid_w[None, :]   # [BH, BW]

    c = tl.arange(0, C)

    # ---- load x[c, ih, iw] as [C, BH, BW] ----
    # offset[c, ih, iw] = c*(Hc*Wc) + ih*Wc + iw
    off_x = (c[:, None, None] * (Hc * Wc)
             + in_h[None, :, None] * Wc
             + in_w[None, None, :])
    mask_x = mask_hw[None, :, :]
    x = tl.load(X + b * (C * Hc * Wc) + off_x, mask=mask_x, other=0.0)  # [C, BH, BW]

    # ---- stats over channels (axis 0) ----
    mean = tl.sum(x, axis=0) / C          # [BH, BW]
    xc = x - mean[None, :, :]             # [C, BH, BW]
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- affine, weight/bias indexed by OUTPUT coords [c, h, w] ----
    off_wb = (c[:, None, None] * (Hc * Wc)
              + h[None, :, None] * Wc
              + w[None, None, :])
    mask_wb = mask_hw[None, :, :]
    wv = tl.load(W + off_wb, mask=mask_wb, other=0.0)  # [C, BH, BW]
    bv = tl.load(B + off_wb, mask=mask_wb, other=0.0)  # [C, BH, BW]

    y = (xc * wv + bv) * rstd[None, :, :]  # [C, BH, BW]

    # ---- store out[b, c, h, w] ----
    off_o = (c[:, None, None] * (Hp * Wp)
             + h[None, :, None] * Wp
             + w[None, None, :])
    mask_o = (h < Hp) & (w < Wp)
    mask_o = mask_o[None, :, :]
    tl.store(OUT + b * (C * Hp * Wp) + off_o, y, mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self._padding = padding  # tuple (left, right, top, bottom)
        self.layer_norm = nn.LayerNorm(num_channels)

    def forward(self, x):
        B, C, Hc, Wc = x.shape
        PL, PR, PT, PB = self._padding
        Hp = Hc + PT + PB
        Wp = Wc + PL + PR
        eps = self.layer_norm.eps
        w = self.layer_norm.weight
        bpar = self.layer_norm.bias
        out = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        BH = 16
        BW = 16
        grid = (B, triton.cdiv(Hp, BH), triton.cdiv(Wp, BW))
        _pad_ln_kernel[grid](
            x, out, w, bpar,
            Hc, Wc, Hp, Wp,
            PL, PT,
            eps,
            C=C, BH=BH, BW=BW,
        )
        return out
