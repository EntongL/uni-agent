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
    h = pid % H
    tmp = pid // H
    w = tmp % W
    b = tmp // W

    base = Xp + (b * C * Hp * Wp) + (h + pT) * Wp + (w + pL)
    offs = tl.arange(0, CBLK)
    mask = offs < C
    ptr = base + offs[:, None] * Hp * Wp
    x = tl.load(ptr, mask=mask[:, None], other=0.0)  # [CBLK,1]

    xflat = tl.reshape(x, (CBLK,))
    mean = tl.sum(xflat, axis=0) / C
    xc = xflat - mean
    var = tl.sum(xc * xc, axis=0) / C
    rstd = tl.math.rsqrt(var + eps)

    g = tl.load(Gamma + offs, mask=mask, other=0.0)
    be = tl.load(Beta + offs, mask=mask, other=0.0)
    y = xc * rstd * g + be  # [CBLK]
    y = tl.reshape(y, (CBLK, 1))

    obase = Out + (b * C * Hp * Wp) + (h + pT) * Wp + (w + pL)
    tl.store(obase + offs[:, None] * Hp * Wp, y, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.C = num_channels
        self.pL, self.pR, self.pT, self.pB = padding
        self.eps = self.layer_norm.eps
        CBLK = triton.next_power_of_2(max(num_channels, 1))
        self.CBLK = CBLK

    def forward(self, x):
        B, C, H, W = x.shape
        pL, pR, pT, pB = self.pL, self.pR, self.pT, self.pB
        Hp, Wp = H + pT + pB, W + pL + pR
        out = torch.zeros((B, C, Hp, Wp), device=x.device, dtype=x.dtype)
        gamma = self.layer_norm.weight
        beta = self.layer_norm.bias
        grid = (B * H * W,)
        _zeroPad_ln_kernel[grid](
            x, gamma, beta, out,
            B, C, Hp, Wp, H, W,
            pL, pT, pR, pB,
            self.eps,
            self.CBLK,
        )
        return out
