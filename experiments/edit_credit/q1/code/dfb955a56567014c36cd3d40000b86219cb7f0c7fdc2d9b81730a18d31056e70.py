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
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    b = tl.program_id(0)
    pid_s = tl.program_id(1)

    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)  # flat spatial index over Hp*Wp
    HpWp = Hp * Wp
    s_ok = s < HpWp
    hp = s // Wp
    wp = s % Wp

    in_h = hp - PT
    in_w = wp - PL
    valid = s_ok & (in_h >= 0) & (in_h < Hc) & (in_w >= 0) & (in_w < Wc)

    c = tl.arange(0, BLOCK_C)
    mask2d = valid[None, :] & (c[:, None] < C)

    xbase = X + b * (C * Hc * Wc)
    # x[c, s] -> xbase + c*(Hc*Wc) + in_h*Wc + in_w   (mask2d shape [C, S])
    x_off = c[:, None] * (Hc * Wc) + in_h[None, :] * Wc + in_w[None, :]
    x = tl.load(xbase + x_off, mask=mask2d, other=0.0)  # [C, S]

    # stats over channels (axis 0)
    mean = tl.sum(x, axis=0) / C  # [S]
    xc = x - mean[None, :]        # [C, S]
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)

    w_off = c[:, None] * (Hc * Wc) + in_h[None, :] * Wc + in_w[None, :]
    wv = tl.load(W + w_off, mask=mask2d, other=0.0)  # [C, S]
    b_off = c[:, None] * Hc * Wc + in_h[None, :] * Wc + in_w[None, :]
    bv = tl.load(B + b_off, mask=mask2d, other=0.0)  # [C, S]

    y = xc * wv + bv              # [C, S]
    y = y * rstd[None, :]

    obase = OUT + b * (C * HpWp)
    o_off = c[:, None] * HpWp + s[None, :]
    omask = valid[None, :] & (c[:, None] < C)
    tl.store(obase + o_off, y, mask=omask)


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

        BLOCK_C = triton.next_power_of_2(max(C, 1))
        BLOCK_S = 32
        grid = (B, triton.cdiv(HpWp, BLOCK_S))
        _pad_ln_kernel[grid](
            x, out, w, bpar,
            Hc, Wc, Hp, Wp,
            PL, PT,
            eps,
            C=C, BLOCK_C=BLOCK_C, BLOCK_S=BLOCK_S,
        )
        return out
