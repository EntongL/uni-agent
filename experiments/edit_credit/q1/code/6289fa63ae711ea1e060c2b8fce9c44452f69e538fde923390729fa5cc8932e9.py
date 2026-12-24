import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(x_ptr, gn_w_ptr, gn_b_ptr, gn_out_ptr, ln_w_ptr, ln_b_ptr, out_ptr,
                  N, C, H, W, S, eps,
                  NCH, NCS, G,
                  BLK_C: tl.constexpr, BLK_S: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)

    # ---- Phase A: GroupNorm over channels of a (b, g) block ----
    b = pid // (G * BLK_C)
    rem = pid % (G * BLK_C)
    g = rem // BLK_C
    c_off = rem % BLK_C
    c0 = g * G

    cidx = c0 + tl.arange(0, BLK_C)
    c_mask = tl.arange(0, BLK_C) < G
    nch = G  # channels per group

    s_off = tl.arange(0, BLK_S)
    total = 0.0
    sum1 = 0.0
    sum2 = 0.0
    cnt = 0
    for k in tl.range(0, S, BLK_S):
        smask = s_off < (S - k)
        mask = smask[None, :] & c_mask[:, None]
        ptr = ((b * C + c0) * S + (s_off[None, :] + k) + cidx[:, None] * S)
        x = tl.load(x_ptr + ptr, mask=mask)
        sum1 += tl.sum(x)
        sum2 += tl.sum(x * x)
        cnt += tl.sum((smask[None, :] & c_mask[:, None]).to(x.dtype))
    total = cnt.to(x_ptr.dtype.element_ty)

    mean = sum1 / total
    var = sum2 / total - mean * mean
    rstd = tl.rsqrt(var + eps)

    for k in tl.range(0, S, BLK_S):
        smask = s_off < (S - k)
        mask = smask[None, :] & c_mask[:, None]
        ptr = ((b * C + c0) * S + (s_off[None, :] + k) + cidx[:, None] * S)
        x = tl.load(x_ptr + ptr, mask=mask)
        w = tl.load(gn_w_ptr + cidx, mask=c_mask)
        bias = tl.load(gn_b_ptr + cidx, mask=c_mask)
        y = (x - mean) * rstd * w[:, None] + bias[:, None]
        tl.store(gn_out_ptr + ptr, y, mask=mask)

    # ---- Phase B: LayerNorm over spatial of a (b, c) ----
    bc = pid % NCH
    b2 = bc // C
    c2 = bc % C
    base = (b2 * C + c2) * S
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
        NCH = N * C

        # pick grid size: max over the two phases, keep under 65535
        g_blk = max(1, G)  # channels per block = G (covers one group)
        nblocks = (G * g_blk)
        prog_gn = N * (C // g_blk)
        grid = max(prog_gn, NCH)
        if grid > 65535:
            grid = 65535
        grid = max(1, grid)

        BLK_S = min(triton.next_power_of_2(S), 512)
        BLK_C = g_blk

        gn_out = torch.empty_like(x)
        out = torch.empty_like(x)
        _gn_ln_kernel[(grid,)](
            x, self.group_norm.weight, self.group_norm.bias, gn_out,
            self.layer_norm.weight, self.layer_norm.bias, out,
            N, C, H, W, S, self.eps,
            NCH, N * C * S, G,
            BLK_C=BLK_C, BLK_S=BLK_S, NPROG=grid,
        )
        return out
