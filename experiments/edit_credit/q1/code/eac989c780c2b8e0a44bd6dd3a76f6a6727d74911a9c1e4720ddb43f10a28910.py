import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(
    X,            # input  [B, C, H*W] contiguous
    GN_G,         # group_norm weight [C] or None
    GN_B,         # group_norm bias [C] or None
    LN_G,         # layer_norm weight [H*W] or None
    LN_B,         # layer_norm bias [H*W] or None
    OUT,          # output [B, C, H*W] contiguous
    B, C, H, W,
    num_groups,
    eps,
    HAS_GN_AFFINE,
    HAS_LN_AFFINE,
):
    b = tl.program_id(0)
    c = tl.program_id(1)

    hw = H * W
    group_size = C // num_groups
    g = c // group_size
    base = b * C * hw + c * hw
    base_off = b * C * hw + (g * group_size) * hw

    offs = tl.arange(0, hw)

    # ---- GroupNorm: mean/var over (C//num_groups, H, W) for this (b, g) ----
    gmean = tl.zeros((hw,), dtype=tl.float32)
    gvar = tl.zeros((hw,), dtype=tl.float32)
    for cc in tl.static_range(group_size):
        ptr = X + base_off + cc * hw + offs
        val = tl.load(ptr).to(tl.float32)
        gmean += val
        gvar += val * val
    gmean = gmean / (group_size * hw)
    gvar = gvar / (group_size * hw) - gmean * gmean
    grstd = tl.sqrt(gvar + eps)

    # ---- Load this channel, group-normalize ----
    ptr = X + base + offs
    val = tl.load(ptr).to(tl.float32)
    xgn = (val - gmean) / grstd
    if HAS_GN_AFFINE:
        gw = tl.load(GN_G + c)
        gb = tl.load(GN_B + c)
        xgn = xgn * gw + gb
    xgn = xgn.to(tl.float32)

    # ---- LayerNorm over (H, W) for this (b, c) ----
    lnmean = tl.sum(xgn, axis=0) / hw
    xc = xgn - lnmean
    lnrstd = tl.sqrt(tl.sum(xc * xc, axis=0) / hw + eps)
    out = xc / lnrstd
    if HAS_LN_AFFINE:
        lw = tl.load(LN_G + offs)
        lb = tl.load(LN_B + offs)
        out = out * lw + lb
    out = out.to(tl.float32)

    tl.store(OUT + base + offs, out)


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
        dev = x.device
        dtype = x.dtype

        gx = self.group_norm.weight.detach() if self.affine else None
        gb = self.group_norm.bias.detach() if self.affine else None
        lg = self.layer_norm.weight.detach() if self.affine else None
        lb = self.layer_norm.bias.detach() if self.affine else None

        x4 = x.contiguous()
        out = torch.empty_like(x4)

        def _g():
            return (B, C)

        _gn_ln_kernel[_g](
            x4, gx, gb, lg, lb, out,
            B, C, H, W,
            self.num_groups,
            self.eps,
            bool(self.affine),
            bool(self.affine),
        )
        return out
