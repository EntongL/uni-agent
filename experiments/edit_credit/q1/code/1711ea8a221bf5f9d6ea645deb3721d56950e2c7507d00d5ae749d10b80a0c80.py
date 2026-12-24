import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(
    X,            # input  [B, C, H*W] contiguous
    GN_G,         # group_norm weight [C] (real buffer, may be unused)
    GN_B,         # group_norm bias [C] (real buffer, may be unused)
    LN_G,         # layer_norm weight [H*W] (real buffer, may be unused)
    LN_B,         # layer_norm bias [H*W] (real buffer, may be unused)
    OUT,          # output [B, C, H*W] contiguous
    B, C, H, W,
    num_groups,
    eps,
    HAS_GN_AFFINE,
    HAS_LN_AFFINE,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)

    hw = H * W
    group_size = C // num_groups
    g = c // group_size
    base = b * C * hw + c * hw
    base_off = b * C * hw + (g * group_size) * hw

    # ---- GroupNorm: E[x], E[x^2] over (C//num_groups, H, W) for this (b, g) ----
    gsum = 0.0
    gsum2 = 0.0
    for cc in tl.static_range(group_size):
        for start in range(0, hw, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < hw
            val = tl.load(X + base_off + cc * hw + offs, mask=m, other=0.0).to(tl.float32)
            gsum += tl.sum(val)
            gsum2 += tl.sum(val * val)
    n = group_size * hw
    gmean = gsum / n
    gvar = gsum2 / n - gmean * gmean
    grstd = tl.sqrt(gvar + eps)

    # ---- Load this channel, group-normalize ----
    offs = tl.arange(0, BLOCK)
    m = offs < hw
    val = tl.load(X + base + offs, mask=m, other=0.0).to(tl.float32)
    xgn = (val - gmean) / grstd
    if HAS_GN_AFFINE:
        gw = tl.load(GN_G + c)
        gb = tl.load(GN_B + c)
        xgn = xgn * gw + gb
    xgn = xgn.to(tl.float32)

    # ---- LayerNorm over (H, W) for this (b, c): stable E[y], E[y^2] ----
    lnsum = 0.0
    lnsum2 = 0.0
    for start in range(0, hw, BLOCK):
        offs2 = start + tl.arange(0, BLOCK)
        m2 = offs2 < hw
        y = tl.load(X + base + offs2, mask=m2, other=0.0).to(tl.float32)
        y = (y - gmean) / grstd
        if HAS_GN_AFFINE:
            gw = tl.load(GN_G + c)
            gb = tl.load(GN_B + c)
            y = y * gw + gb
        lnsum += tl.sum(y)
        lnsum2 += tl.sum(y * y)
    lnmean = lnsum / hw
    lnrstd = tl.sqrt(lnsum2 / hw - lnmean * lnmean + eps)

    out = (xgn - lnmean) / lnrstd
    if HAS_LN_AFFINE:
        lw = tl.load(LN_G + offs, mask=m, other=0.0)
        lb = tl.load(LN_B + offs, mask=m, other=0.0)
        out = out * lw + lb
    out = out.to(tl.float32)

    tl.store(OUT + base + offs, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

    def forward(self, x):
        B, C, H, W = x.shape
        hw = H * W

        if self.affine:
            gx = self.group_norm.weight.detach()
            gb = self.group_norm.bias.detach()
            lg = self.layer_norm.weight.detach()
            lb = self.layer_norm.bias.detach()
        else:
            one = torch.ones(1, device=x.device, dtype=x.dtype)
            zero = torch.zeros(1, device=x.device, dtype=x.dtype)
            gx = one
            gb = zero
            lg = one
            lb = zero

        x4 = x.contiguous()
        out = torch.empty_like(x4)

        _gn_ln_kernel[(B, C)](
            x4, gx, gb, lg, lb, out,
            B, C, H, W,
            self.num_groups,
            self.eps,
            bool(self.affine),
            bool(self.affine),
            BLOCK=128,
        )
        return out
