import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeroPad_ln_kernel(
    Xp, Gamma, Beta, Out,
    B, C, Hp, Wp, H, W,
    pL, pT, pR, pB,
    eps,
    CBLK: tl.constexpr,
):
    pid = tl.program_id(0)
    w = pid % Wp
    rem = pid // Wp
    h = rem % Hp
    b = rem // Hp

    src_h = h - pT
    src_w = w - pL
    inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    offs = tl.arange(0, CBLK)
    cmask = offs < C

    base = Xp + (b * C * H * W) + src_h * W + src_w
    mask2d = cmask[:, None] & inb
    ptr = base + offs[:, None] * H * W
    x = tl.load(ptr, mask=cmask[:, None], other=0.0)  # [CBLK,1] over valid C only
    xflat = tl.reshape(x, (CBLK,))

    # inb applies uniformly across C for a given (b,h,w); broadcast to CBLK
    inb_flat = inb
    cm = cmask & inb_flat  # lanes that actually hold a real (non-zero) value
    # mean/var over the real C values only
    xw = tl.where(cm, xflat, 0.0)
    mean = tl.sum(xw, axis=0) / C
    xc = tl.where(cm, xflat - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    rstd = tl.math.rsqrt(var + eps)

    g = tl.load(Gamma + offs, mask=cmask, other=0.0)
    be = tl.load(Beta + offs, mask=cmask, other=0.0)
    y = tl.where(cm, xc * rstd * g + be, 0.0)  # [CBLK]
    y = tl.reshape(y, (CBLK, 1))

    obase = Out + (b * C * Hp * Wp) + h * Wp + w
    tl.store(obase + offs[:, None] * Hp * Wp, y, mask=cmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.C = num_channels
        self.pL, self.pR, self.pT, self.pB = padding
        self.eps = self.layer_norm.eps
        self.CBLK = triton.next_power_of_2(max(num_channels, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        pL, pR, pT, pB = self.pL, self.pR, self.pT, self.pB
        Hp, Wp = H + pT + pB, W + pL + pR
        out = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)
        gamma = self.layer_norm.weight
        beta = self.layer_norm.bias
        grid = (B * Hp * Wp,)
        _zeroPad_ln_kernel[grid](
            x, gamma, beta, out,
            B, C, Hp, Wp, H, W,
            pL, pT, pR, pB,
            self.eps,
            self.CBLK,
        )
        return out
