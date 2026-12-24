import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gn_ln_fused(x_ptr, gn_w_ptr, gn_b_ptr, gn_out_ptr, ln_w_ptr, ln_b_ptr, out_ptr,
                 N, C, H, W, S, eps,
                 CH: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    g = pid % C

    offs = tl.arange(0, BLK)

    # ---- Phase A: GroupNorm over the whole (b, g) group ----
    # The group's channels c0..c0+CH-1 are contiguous in [b*C*S, (b*C+CH)*S).
    base0 = (b * C + g) * S
    sum1 = 0.0
    sum2 = 0.0
    for kk in tl.range(0, CH * S, BLK):
        idx = base0 + (kk + offs)
        m = (kk + offs) < (CH * S)
        x = tl.load(x_ptr + idx, mask=m)
        sum1 += tl.sum(x)
        sum2 += tl.sum(x * x)
    total = (CH * S).to(x_ptr.dtype.element_ty)

    mean = sum1 / total
    var = sum2 / total - mean * mean
    rstd = tl.rsqrt(var + eps)

    # store GroupNorm output into a contiguous scratch buffer (same layout as x)
    for cc in tl.range(0, CH):
        w = tl.load(gn_w_ptr + g + cc)
        bias = tl.load(gn_b_ptr + g + cc)
        cbase = (b * C + g + cc) * S
        for k in tl.range(0, S, BLK):
            idx = cbase + (k + offs)
            m = (k + offs) < S
            x = tl.load(x_ptr + idx, mask=m)
            y = (x - mean) * rstd * w + bias
            tl.store(gn_out_ptr + idx, y, mask=m)

    # ---- Phase B: LayerNorm over spatial of each channel in this group ----
    for cc in tl.range(0, CH):
        cbase = (b * C + g + cc) * S
        smask = offs < S
        y = tl.load(gn_out_ptr + cbase + offs, mask=smask)
        m2 = tl.sum(y) / S
        yc = tl.where(smask, y - m2, 0.0)
        v2 = tl.sum(yc * yc) / S
        r2 = tl.rsqrt(v2 + eps)
        lw = tl.load(ln_w_ptr + offs, mask=smask)
        lb = tl.load(ln_b_ptr + offs, mask=smask)
        out = yc * r2 * lw + lb
        tl.store(out_ptr + cbase + offs, out, mask=smask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.normalized_shape = tuple(normalized_shape)

    def forward(self, x):
        N, C, H, W = x.shape
        S = H * W
        G = self.num_groups
        CH = C // G  # channels per group

        BLK = triton.next_power_of_2(S)
        BLK = min(BLK, 512)

        grid = N * G
        if grid > 65535:
            grid = 65535
        grid = max(1, grid)

        gn_out = torch.empty_like(x)
        out = torch.empty_like(x)
        _gn_ln_fused[(grid,)](
            x, self.group_norm.weight, self.group_norm.bias, gn_out,
            self.layer_norm.weight, self.layer_norm.bias, out,
            N, C, H, W, S, self.eps,
            CH=CH, BLK=BLK,
        )
        return out
