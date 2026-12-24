import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused torch.roll(shift=(s,s,s), dims=(0,1,2)) + BatchNorm3d, in place on `x`.
#
# BatchNorm3d normalizes each channel c over the reduction set (b,h,w,d):
#   y(b,c,h,w,d) = g[c] * rstd[c] * (rollx(b,c,h,w,d) - mean[c]) + beta[c]
# where rollx(b,c,h,w,d) = x[b+s, c, h+s, w+s, d+s] (cyclic) and
#   mean[c] = (1/N) sum_{b,h,w,d} rollx,  var[c] = E[x^2] - mean^2,  rstd = 1/sqrt(var+eps),
# with N = B*H*W*D.  Reductions are gathered through the roll permutation; because a
# cyclic shift is a bijection, the multiset of values per channel is invariant, so
# reducing over the permuted set equals reducing over the natural set.
#
# The reference leaves the module running buffers frozen here (a frozen in-place BN
# leaves them unchanged), so this candidate likewise does not touch running_mean/var.


@triton.jit
def _rollbn_reduce(
    x, rm, rv,
    B, C, H, W, D,
    sB, sH, sW, sD,
    NCHWD,
    BPD: tl.constexpr,
):
    c = tl.program_id(0)
    cell = tl.program_id(1)

    # deinterleave the flat group coordinate cell in [0, H*W*D) -> (h, w, d)
    wd = W * D
    d = cell % D
    qh = (cell - d) // D
    w = qh % W
    h = (qh - w) // W

    # flat linear offset o in [0, NCHWD) -> (b, hb, wb, db);  o = b*NCHWD + hb*wd + wb*D + db
    offs = tl.arange(0, BPD)
    b = offs // NCHWD
    rem = offs - b * NCHWD
    hb = rem // wd
    remw = rem - hb * wd
    wb = remw // D
    db = remw - wb * D

    # destination -> source cyclic map for the fused roll
    sb = (b + sB) % B
    sh = (hb + sH) % H
    sw = (wb + sW) % W
    sd = (db + sD) % D

    # src linear index for rollx(o) = x[sb, c, sh, sw, sd]
    base = (sb * C + c) * (H * W * D)
    lin = base + (sh * W + sw) * D + sd + (hb * W + wb) * D + db
    val = tl.load(x + lin)
    tl.atomic_add(rm + c, tl.sum(val))
    tl.atomic_add(rv + c, tl.sum(val * val))


@triton.jit
def _rollbn_apply(
    x, gamma, beta, rm, rv,
    B, C, H, W, D,
    sB, sH, sW, sD,
    NCHWD,
    eps,
    N,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)

    # deinterleave row -> (b, c, h, w, d)  [row = b*NCHWD + c*HWD + h*wd + w*D + d]
    HWD = H * W * D
    wd = W * D
    d = row % D
    qw = (row - d) // D
    w = qw % W
    h = (qw - w) // W
    rem = row - (h * W + w) * D - d
    c = rem // HWD
    b = rem // NCHWD

    off = tl.arange(0, BLOCK_D)
    mask = off < D

    # src linear index for rollx(row) = x[sb, c, sh, sw, sd]  [sd = d + off]
    sb = (b + sB) % B
    sh = (h + sH) % H
    sw = (w + sW) % W
    base = (sb * C + c) * HWD + (sh * W + sw) * D
    lin = base + d + off
    val = tl.load(x + lin, mask=mask)

    # per-channel normalization constants
    mean = tl.load(rm + c) / N
    inv_m2 = tl.load(rv + c) / N
    var = inv_m2 - mean * mean
    rstd = tl.rsqrt(var + eps)
    g = tl.load(gamma + c)
    be = tl.load(beta + c)
    scale = g * rstd
    shift = be - mean * scale
    out = val * scale + shift
    tl.store(x + lin, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        eps = self.batchnorm.eps
        gamma = self.batchnorm.weight
        beta = self.batchnorm.bias

        s = self.roll_amount
        sB = (s % B + B) % B
        sH = (s % H + H) % H
        sW = (s % W + W) % W
        sD = (s % D + D) % D

        NCHWD = C * H * W * D
        N = B * H * W * D

        rm = torch.zeros(C, dtype=x.dtype, device=x.device)
        rv = torch.zeros(C, dtype=x.dtype, device=x.device)

        # ---- pass 1: fused roll + reduction (gather over (b,hb,wb,db)) ----
        BPD = 256
        grid_r = (C, (H * W * D + BPD - 1) // BPD)
        _rollbn_reduce[grid_r](
            x, rm, rv,
            B, C, H, W, D,
            sB, sH, sW, sD,
            NCHWD,
            BPD=BPD,
        )

        # ---- pass 2: fused roll + affine + store ----
        BD = max(1, triton.next_power_of_2(D))
        _rollbn_apply[(B * H * W * D,)](
            x, gamma, beta, rm, rv,
            B, C, H, W, D,
            sB, sH, sW, sD,
            NCHWD,
            eps,
            N,
            BLOCK_D=BD,
        )
        return x
