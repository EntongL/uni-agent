import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gn_ln_fused(x_ptr, gn_w_ptr, gn_b_ptr, gn_out_ptr, ln_w_ptr, ln_b_ptr, out_ptr,
                 N, C, H, W, S, eps,
                 CC: tl.constexpr, GG: tl.constexpr, BLK_S: tl.constexpr):
    pid = tl.program_id(0)

    # ---- Phase A: GroupNorm over the whole (b, group) ----
    # c = channel (0..C-1); g = c // GG selects its group. Each program
    # covers one (b, c) and normalizes that channel by its group's stats.
    b = pid // C
    c = pid % C
    g = c // GG
    c0 = g * GG
    gch = C // GG  # channels per group (static)

    cc = tl.arange(0, gch)
    s_off = tl.arange(0, BLK_S)

    sum1 = 0.0
    sum2 = 0.0
    for k in tl.range(0, S, BLK_S):
        smask = s_off < (S - k)
        ptr = ((b * C + c0) * S + (s_off[None, :] + k) + cc[:, None] * S)
        xv = tl.load(x_ptr + ptr, mask=smask[None, :])
        sum1 += tl.sum(xv)
        sum2 += tl.sum(xv * xv)
    total = (gch * S).to(x_ptr.dtype.element_ty)

    mean = sum1 / total
    var = sum2 / total - mean * mean
    rstd = tl.rsqrt(var + eps)

    # normalize this program's channel c
    w = tl.load(gn_w_ptr + c)
    bias = tl.load(gn_b_ptr + c)
    base = (b * C + c) * S
    for k in tl.range(0, S, BLK_S):
        idx = base + (k + s_off)
        smask = (k + s_off) < S
        xv = tl.load(x_ptr + idx, mask=smask)
        y = (xv - mean) * rstd * w + bias
        tl.store(gn_out_ptr + idx, y, mask=smask)

    # ---- Phase B: LayerNorm over spatial of (b, c) ----
    smask2 = s_off < S
    y = tl.load(gn_out_ptr + base + s_off, mask=smask2)
    m2 = tl.sum(y) / S
    yc = tl.where(smask2, y - m2, 0.0)
    v2 = tl.sum(yc * yc) / S
    r2 = tl.rsqrt(v2 + eps)
    lw = tl.load(ln_w_ptr + s_off, mask=smask2)
    lb = tl.load(ln_b_ptr + s_off, mask=smask2)
    out = yc * r2 * lw + lb
    tl.store(out_ptr + base + s_off, out, mask=smask2)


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

        BLK_S = min(triton.next_power_of_2(S), 512)
        grid = N * C
        if grid > 65535:
            grid = 65535
        grid = max(1, grid)

        gn_out = torch.empty_like(x)
        out = torch.empty_like(x)
        _gn_ln_fused[(grid,)](
            x, self.group_norm.weight, self.group_norm.bias, gn_out,
            self.layer_norm.weight, self.layer_norm.bias, out,
            N, C, H, W, S, self.eps,
            CC=C, GG=G, BLK_S=BLK_S,
        )
        return out
