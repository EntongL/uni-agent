import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(
    X, OUT, W, B,
    C, Hc, Wc, Hp, Wp,
    PL, PT,
    eps,
    BS: tl.constexpr,
):
    b = tl.program_id(0)
    ps = tl.program_id(1)

    s = ps * BS + tl.arange(0, BS)             # [S] flat output spatial index
    HpWp = Hp * Wp
    s_ok = s < HpWp
    hp = s // Wp                               # [S]
    wp = s % Wp                                # [S]

    in_h = hp - PT
    in_w = wp - PL
    valid = s_ok & (in_h >= 0) & (in_h < Hc) & (in_w >= 0) & (in_w < Wc)  # [S]

    c = tl.arange(0, C)                        # [C]
    m2d = valid[None, :]                       # [1, S] -> broadcast to [C, S]

    Xb = X + b * (C * Hc * Wc)
    OB = OUT + b * (C * HpWp)

    # x[c, s] = Xb[c, in_h, in_w]
    x_off = (c[:, None] * (Hc * Wc)
             + in_h[None, :] * Wc
             + in_w[None, :])                  # [C, S]
    x = tl.load(Xb + x_off, mask=m2d, other=0.0)   # [C, S]

    # LayerNorm stats over channel axis (axis 0)
    mean = tl.sum(x, axis=0) / C               # [S]
    xc = x - mean[None, :]                     # [C, S]
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)            # [S]

    # weight/bias indexed by OUTPUT coords [c, hp, wp]
    wb_off = (c[:, None] * (Hc * Wc)
              + hp[None, :] * Wc
              + wp[None, :])                   # [C, S]
    wv = tl.load(W + wb_off, mask=m2d, other=0.0)   # [C, S]
    bv = tl.load(B + wb_off, mask=m2d, other=0.0)   # [C, S]

    y = (xc * wv + bv) * rstd[None, :]         # [C, S]

    # out[b, c, hp, wp]
    o_off = c[:, None] * HpWp + s[None, :]     # [C, S]
    tl.store(OB + o_off, y, mask=m2d)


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
        HpWp = Hp * Wp
        eps = self.layer_norm.eps
        w = self.layer_norm.weight
        bpar = self.layer_norm.bias
        out = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        BS = 32
        grid = (B, triton.cdiv(HpWp, BS))
        _pad_ln_kernel[grid](
            x, out, w, bpar,
            C=C, Hc=Hc, Wc=Wc, Hp=Hp, Wp=Wp,
            PL=PL, PT=PT,
            eps=eps,
            BS=BS,
        )
        return out
