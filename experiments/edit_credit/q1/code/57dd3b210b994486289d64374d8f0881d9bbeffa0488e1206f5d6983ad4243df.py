import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_kernel(X, Wt, Bt, Y,
               C, HP, WP, BL: tl.constexpr):
    # Each program handles one (b, h, w) and the C-dim vector (LN axis).
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // WP
    w = hw % WP

    offs = tl.arange(0, BL)
    cmask = offs < C

    base = b * (C * HP * WP) + (h * WP + w)
    # X is contiguous [B, C, HP, WP] -> element (b, c, h, w) at b*(C*HP*WP) + c*(HP*WP) + h*WP + w
    x = tl.load(X + base + offs * (HP * WP), mask=cmask, other=0.0)

    mean = tl.sum(x, 0) / C
    xc = x - mean
    var = tl.sum(xc * xc, 0) / C
    rstd = tl.rsqrt(var + 1e-5)
    y = xc * rstd

    wgt = tl.load(Wt + offs, mask=cmask, other=0.0)
    bts = tl.load(Bt + offs, mask=cmask, other=0.0)
    y = y * wgt + bts

    tl.store(Y + base + offs * (HP * WP), y, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        # Reuse the reference modules so the default padding tuple is expanded
        # exactly as nn.ZeroPad2d does (default 4-tuple -> [1,1,2,2] = left,top,right,bottom)
        # and so LayerNorm uses the same axis/eps/weight/bias as the reference.
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.num_channels = num_channels
        self.eps = self.layer_norm.eps

    def forward(self, x):
        # Exact reference spatial path (identical buffer expansion + zero fill).
        x = self.padding(x)
        Bsz, C, HP, WP = x.shape
        xp = x.contiguous()

        # Buffers as contiguous 1-D views for the Triton kernel.
        wt = self.layer_norm.weight.reshape(-1).contiguous()
        bt = self.layer_norm.bias.reshape(-1).contiguous()

        y = torch.empty_like(xp)

        BL = triton.next_power_of_2(C)
        _ln_kernel[(Bsz, HP * WP)](
            xp, wt, bt, y,
            C, HP, WP, BL,
        )
        return y
