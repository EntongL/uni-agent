import torch
import torch.nn as nn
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
def _pad_ln_kernel(X, Wt, Bt, Y,
                   H, Wd, C, HP, WP,
                   top, left, eps,
                   BL: tl.constexpr, BC: tl.constexpr):
    # LayerNorm over the C axis at each spatial (h, w) position, exactly as the
    # reference computes it (ZeroPad2d -> transpose(1,-1) -> LayerNorm(C) ->
    # transpose(1,-1)).  The zero-pad fill is reconstructed in-kernel from the
    # (h, w) -> (inH, inW) interior mapping (no torch pad op).  For a fixed
    # (b, h, w) the C values are gathered with stride (H*Wd) and are the
    # reference's C-axis LN input; LN is order-invariant so no transpose is
    # needed to obtain the identical per-(h, w) C-axis LN result.
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // WP
    w = hw % WP

    co = tl.arange(0, BC)
    cmask = co < C

    inH = h - top
    inW = w - left
    interior = (inH >= 0) & (inH < H) & (inW >= 0) & (inW < Wd)

    off = b * (C * H * Wd) + inH * Wd + inW
    x = tl.load(X + off + co * (H * Wd),
                mask=cmask & (interior & (co < C)), other=0.0)  # c-values at (h, w)

    m = tl.sum(x, 0) / C
    xc = x - m
    var = tl.sum(xc * xc, 0) / C
    rstd = tl.rsqrt(var + eps)
    y = xc * rstd

    wgt = tl.load(Wt + co, mask=cmask, other=0.0)
    bts = tl.load(Bt + co, mask=cmask, other=0.0)
    y = y * wgt + bts

    tl.store(Y + ((b * HP + h) * WP + w) + co, y, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        # Keep the real LayerNorm so the weight/bias buffers (and eps) match the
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

        y = torch.empty((Bsz, C, HP, WP), device=x.device, dtype=x.dtype)
        wt = self.layer_norm.weight.reshape(-1).contiguous()
        bt = self.layer_norm.bias.reshape(-1).contiguous()

        BL = triton.next_power_of_2(max(C, HP * WP))
        _pad_ln_kernel[(Bsz, HP * WP)](
            x, wt, bt, y,
            H, Wd, C, HP, WP,
            top, left, self.eps,
            BL, triton.next_power_of_2(C),
        )
        return y
