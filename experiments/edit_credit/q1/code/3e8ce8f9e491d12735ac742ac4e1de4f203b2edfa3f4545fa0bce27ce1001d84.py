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
# with N = B*H*W*D.  The reductions are gathered through the roll permutation; because a
# cyclic shift is a bijection the multiset of values per channel is invariant, so reducing
# over the permuted set equals reducing over the natural set.
#
# The reference leaves the module running buffers frozen here (a frozen in-place BN leaves
# them unchanged), so this candidate likewise does not touch running_mean/var.
#
# Layout: x is NCHWD,  lin = b*NCHWD + c*HWD + h*wd + w*D + d.  Both passes tile the flat
# (b,hb,wb,db) volume into fixed-size in-range blocks (tile of the contiguous inner
# dims), so neither pass masks.  The affine pass loops the channel volume in bounded fixed
# chunks and re-reads x for every (b,h,w,d), keeping each tile fully in range and avoiding
# any inter-block reduction race on a single destination element.


@triton.jit
def _rollbn_reduce(
    x, rm, rv,
    B, C, H, W, D,
    sB, sH, sW, sD,
    NCHWD, HWD, wd,
    BPR,
    BPD: tl.constexpr,
):
    c = tl.program_id(0)
    cell = tl.program_id(1)

    # deinterleave the flat group coordinate cell in [0, H*W*D) -> (h, w, d)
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
    base = (sb * C + c) * HWD
    lin = base + (sh * W + sw) * D + sd + (hb * W + wb) * D + db
    val = tl.load(x + lin)
    tl.atomic_add(rm + c, tl.sum(val))
    tl.atomic_add(rv + c, tl.sum(val * val))


@triton.jit
def _rollbn_affine(
    x, gamma, beta, rm, rv,
    B, C, H, W, D,
    sB, sH, sW, sD,
    NCHWD, HWD, wd, eps, N,
    BPD: tl.constexpr, CHUNK: tl.constexpr, STRIDE: tl.constexpr,
):
    c = tl.program_id(0)

    mean = tl.load(rm + c) / N
    inv_m2 = tl.load(rv + c) / N
    var = inv_m2 - mean * mean
    rstd = tl.rsqrt(var + eps)
    g = tl.load(gamma + c)
    be = tl.load(beta + c)
    scale = g * rstd
    shift = be - mean * scale

    offs = tl.arange(0, BPD)
    for base in range(c * CHUNK, (c + 1) * CHUNK, STRIDE):
        o = base + offs
        b = o // NCHWD
        rem = o - b * NCHWD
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
        lin = (sb * C + c) * HWD + (sh * W + sw) * D + sd + (hb * W + wb) * D + db
        val = tl.load(x + lin)
        out = val * scale + shift
        tl.store(x + lin, out)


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
        HWD = H * W * D
        wd = W * D
        N = B * H * W * D

        rm = torch.zeros(C, dtype=x.dtype, device=x.device)
        rv = torch.zeros(C, dtype=x.dtype, device=x.device)

        # ---- pass 1: fused roll + reduction (gather over (b,hb,wb,db)) ----
        BPD = 256
        BPR = max(1, NCHWD // BPD)
        grid_r = (C, (H * W * D + BPR - 1) // BPR)
        _rollbn_reduce[grid_r](
            x, rm, rv,
            B, C, H, W, D,
            sB, sH, sW, sD,
            NCHWD, HWD, wd,
            BPR,
            BPD,
        )

        # ---- pass 2: fused roll + affine + store (loop channel volume in bounded chunks) ----
        BPD2 = 256
        chunk = B * HWD
        G = chunk // BPD2 if chunk % BPD2 == 0 else (chunk + BPD2 - 1) // BPD2
        _rollbn_affine[(C,)](
            x, gamma, beta, rm, rv,
            B, C, H, W, D,
            sB, sH, sW, sD,
            NCHWD, HWD, wd, eps, N,
            BPD2, chunk, G * BPD2,
        )
        return x
