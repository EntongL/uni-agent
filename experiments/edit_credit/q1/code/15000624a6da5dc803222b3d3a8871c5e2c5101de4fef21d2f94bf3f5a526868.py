import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(X, OUT, WEIGHT, BIAS,
                       C, H, W, HP, WP,
                       padL, padT,
                       BC: tl.constexpr,
                       LN_EPS):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    c = tl.arange(0, BC)
    cmask = c < C

    src_h = pid_h - padT
    src_w = pid_w - padL
    inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    # gather x[b, c, src_h, src_w] for all c  (LN normalizes over the C axis)
    # x offset: b*(C*H*W) + c*(H*W) + src_h*W + src_w
    xoff = (pid_b * C + c) * (H * W) + src_h * W + src_w
    mask = cmask & inb
    x = tl.load(X + xoff, mask=mask, other=0.0)

    n = C
    mean = tl.sum(x) / n
    xc = x - mean
    var = tl.sum(xc * xc) / n
    rstd = 1.0 / tl.sqrt(var + LN_EPS)

    wv = tl.load(WEIGHT + c, mask=cmask, other=0.0)
    bv = tl.load(BIAS + c, mask=cmask, other=0.0)

    y = xc * rstd * wv + bv
    y = tl.where(mask, y, 0.0)

    # out[b, c, hp, wp] offset: b*(C*HP*WP) + c*(HP*WP) + pid_h*WP + pid_w
    ooff = (pid_b * C + c) * (HP * WP) + pid_h * WP + pid_w
    tl.store(OUT + ooff, y, mask=cmask)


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

        # next power of two >= C for the channel vector
        BC = 1
        while BC < C:
            BC *= 2

        grid = (B, HP, WP)
        _zeropad_ln_kernel[grid](
            x, out, weight, bias,
            C, H, W, HP, WP,
            self.padL, self.padT,
            BC=BC,
            LN_EPS=self.eps,
        )
        return out
