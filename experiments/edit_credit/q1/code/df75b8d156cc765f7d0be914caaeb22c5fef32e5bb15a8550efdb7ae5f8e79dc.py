import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


def _expand_pad(pad):
    # Mirror torch.nn.ZeroPad2d buffer expansion (default 4-tuple -> [1,1,2,2]
    # = left, top, right, bottom; 3-tuple -> l=t=r=b; int -> l=t=r=b).
    if isinstance(pad, int):
        pad = [pad] * 4
    elif len(pad) == 3:
        pad = [pad[0]] * 2 + [pad[1]] * 2 + [pad[2]] * 2
    elif len(pad) == 4:
        pad = list(pad)
    else:
        raise ValueError("padding must be int, 3- or 4-tuple")
    return pad[0], pad[1], pad[2], pad[3]  # left, top, right, bottom


@triton.jit
def _ln_axisC_kernel(X, Wt, Bt, Y,
                     HP, WP, C, eps, BC: tl.constexpr):
    # LN over the C axis at each spatial (h, w) position.
    # X is the zero-padded tensor [B, C, HP, WP] (contiguous).
    # For a fixed (b, h, w) the C values are contiguous (stride 1) starting at
    # offset (b*HP + h)*WP + w; LN is order-invariant so no transpose is needed.
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // WP
    w = hw % WP

    co = tl.arange(0, BC)
    cmask = co < C
    base = (b * HP + h) * WP + w
    x = tl.load(X + base + co, mask=cmask, other=0.0)   # [BC] values for c in 0..C-1

    m = tl.sum(x, 0) / C
    xc = x - m
    var = tl.sum(xc * xc, 0) / C
    rstd = tl.rsqrt(var + eps)
    y = xc * rstd

    wgt = tl.load(Wt + co, mask=cmask, other=0.0)
    bts = tl.load(Bt + co, mask=cmask, other=0.0)
    y = y * wgt + bts

    tl.store(Y + base + co, y, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        # Keep the real LayerNorm so weight/bias buffers (and eps) match the
        # reference exactly; the LN math itself runs in the Triton kernel.
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = padding
        self.num_channels = num_channels
        self.eps = self.layer_norm.eps

    def forward(self, x):
        x = x.contiguous()
        Bsz, C, H, Wd = x.shape
        left, top, right, bottom = _expand_pad(self.padding)
        HP = H + top + bottom
        WP = Wd + left + right

        # ZeroPad2d semantics via F.pad (left, top, right, bottom), zero fill.
        xp = F.pad(x, (left, right, top, bottom), mode="constant", value=0)
        xp = xp.contiguous()

        wt = self.layer_norm.weight.reshape(-1).contiguous()
        bt = self.layer_norm.bias.reshape(-1).contiguous()

        y = torch.empty((Bsz, C, HP, WP), device=x.device, dtype=x.dtype)

        BC = triton.next_power_of_2(C)
        _ln_axisC_kernel[(Bsz, HP * WP)](
            xp, wt, bt, y,
            HP, WP, C, self.eps, BC,
        )
        return y
