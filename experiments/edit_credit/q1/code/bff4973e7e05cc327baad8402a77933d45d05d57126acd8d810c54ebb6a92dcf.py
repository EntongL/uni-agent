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

    src_h = h0 - padT + hh
    src_w = w0 - padL + ww

    base = X + b * C * H * W
    mask_hw = (src_h[:, None] >= 0) & (src_h[:, None] < H) & \
              (src_w[None, :] >= 0) & (src_w[None, :] < W)
    mask_ch = ch[None, None, :] < C
    mask3 = mask_hw[:, :, None] & mask_ch

    x = tl.load(base + src_h[:, None, None] * (W * C) +
                src_w[None, :, None] * C + ch[None, None, :],
                mask=mask3, other=0.0)

    mean = tl.sum(x, axis=2) / C
    xc = x - mean[:, :, None]
    var = tl.sum(xc * xc, axis=2) / C
    rstd = 1.0 / tl.sqrt(var + LN_EPS)

    w = tl.load(WEIGHT + ch)
    bvec = tl.load(BIAS + ch)

    y = xc * rstd[:, :, None] * w[None, None, :] + bvec[None, None, :]

    obase = OUT + b * C * HP * WP
    tl.store(obase + (h0 + hh)[:, None, None] * (WP * C) +
             (w0 + ww)[None, :, None] * C + ch[None, None, :],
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
