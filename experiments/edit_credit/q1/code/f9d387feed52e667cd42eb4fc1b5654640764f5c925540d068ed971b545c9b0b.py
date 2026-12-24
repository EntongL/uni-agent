import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(X, OUT, WEIGHT, BIAS,
                       C, H, W, HP, WP,
                       padL, padT,
                       BLOCK_H: tl.constexpr,
                       BLOCK_W: tl.constexpr,
                       LN_EPS):
    b = tl.program_id(0)
    hpid = tl.program_id(1)
    wpid = tl.program_id(2)

    h0 = hpid * BLOCK_H
    w0 = wpid * BLOCK_W

    hh = tl.arange(0, BLOCK_H)
    ww = tl.arange(0, BLOCK_W)
    ch = tl.arange(0, 32)

    sh3 = (h0 - padT + hh)[:, None, None]
    sw3 = (w0 - padL + ww)[None, :, None]
    ch3 = ch[None, None, :]

    sh2 = (h0 - padT + hh)[:, None]
    sw2 = (w0 - padL + ww)[None, :]

    inb = (sh2 >= 0) & (sh2 < H) & (sw2 >= 0) & (sw2 < W)
    mask3 = inb[:, :, None] & (ch3 < C)

    base = X + b * C * H * W
    x = tl.load(base + sh3 * (W * C) + sw3 * C + ch3,
                mask=mask3, other=0.0)

    mean = tl.sum(x, axis=2) / C
    xc = x - mean[:, :, None]
    var = tl.sum(xc * xc, axis=2) / C
    rstd = 1.0 / tl.sqrt(var + LN_EPS)

    w = tl.load(WEIGHT + ch)
    bvec = tl.load(BIAS + ch)

    y = xc * rstd[:, :, None] * w[None, None, :] + bvec[None, None, :]

    oh3 = (h0 + hh)[:, None, None]
    ow3 = (w0 + ww)[None, :, None]
    obase = OUT + b * C * HP * WP
    tl.store(obase + oh3 * (WP * C) + ow3 * C + ch3,
             y, mask=mask3)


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

        BH = 8
        BW = 8
        grid = (B, triton.cdiv(HP, BH), triton.cdiv(WP, BW))
        _zeropad_ln_kernel[grid](
            x, out, weight, bias,
            C, H, W, HP, WP,
            self.padL, self.padT,
            BLOCK_H=BH, BLOCK_W=BW,
            LN_EPS=self.eps,
        )
        return out
