import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(X, OUT, WEIGHT, BIAS,
                       C, H, W, HP, WP,
                       padL, padT,
                       BW: tl.constexpr,
                       LN_EPS):
    b = tl.program_id(0)
    hp = tl.program_id(1)
    wp = tl.program_id(2)

    c = tl.arange(0, 32)
    w = wp * BW + tl.arange(0, BW)

    ch_mask = c < C
    src_w = w - padL
    inb = (src_w >= 0) & (src_w < W) & (hp - padT >= 0) & (hp - padT < H)

    base = X + b * C * H * W + (hp - padT) * (W * C)
    # x[c, w] = padded_x[b, c, hp, w] = x_in[b, c, hp-padT, w-padL]
    off = c[:, None] * (W * C) + src_w[None, :] * C + c[:, None]
    mask = inb[None, :] & ch_mask[:, None]
    x = tl.load(base + off, mask=mask, other=0.0)

    # LN over the W axis (size 128 = C*W); feature index f = c*W + w
    mean = tl.sum(x, axis=1) / 128
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / 128
    rstd = 1.0 / tl.sqrt(var + LN_EPS)

    feat = c[:, None] * W + w[None, :]
    wv = tl.load(WEIGHT + feat, mask=ch_mask[:, None], other=0.0)
    bv = tl.load(BIAS + feat, mask=ch_mask[:, None], other=0.0)

    y = xc * rstd[:, None] * wv + bv

    # store into out[b, c, hp, w]: offset c*(HP*WP) + hp*WP + w
    oidx = c[:, None] * (HP * WP) + hp * WP + w[None, :]
    obase = OUT + b * C * HP * WP
    tl.store(obase + oidx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.C = num_channels
        self.padL = padding[0]
        self.padR = padding[1]
        self.padT = padding[2]
        self.padB = padding[3]
        self.eps = self.layer_norm.eps

    def forward(self, x):
        B, C, H, W = x.shape
        HP = H + self.padT + self.padB
        WP = W + self.padL + self.padR

        out = torch.empty((B, C, HP, WP), dtype=x.dtype, device=x.device)
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias

        BW = 8
        grid = (B, HP, triton.cdiv(WP, BW))
        _zeropad_ln_kernel[grid](
            x, out, weight, bias,
            C, H, W, HP, WP,
            self.padL, self.padT,
            BW=BW,
            LN_EPS=self.eps,
        )
        return out
