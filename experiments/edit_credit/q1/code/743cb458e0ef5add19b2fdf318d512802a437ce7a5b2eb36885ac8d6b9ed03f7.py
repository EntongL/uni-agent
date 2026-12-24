import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: out = BatchNorm3d(torch.roll(x, shifts=(k,k,k), dims=(0,1,2)))
#
# On a 5-D tensor (N,C,H,W,D) torch.roll(..., dims=(0,1,2)) shifts the FIRST
# three axes: N, C, H  (NOT N,H,W).  Direction: out[p] = in[p - k] (wrapped).
#   rolled[i, j, kk, l, m] = x[(i-k)%N, (j-k)%C, (kk-k)%H, l, m]
# W and D are untouched.  Because the C axis is shifted, a rolled value in
# output channel j comes from input channel (j-k)%C  (a between-channel move).
#
# The module is in TRAINING mode -> BatchNorm3d uses per-channel batch stats
# (mean / BIASed var over the (N,H,W,D) axes) with eps=1e-5, then affine:
#   out = (rolled - mu_j) * rsqrt(var_j + eps) * weight_j + beta_j
#
# For output channel j every rolled value is a pure (N,H,W,D) permutation of
# input channel (j-k)%C, so output channel j's batch mean/var == input channel
# (j-k)%C's batch mean/var over (N,H,W,D).  We compute each input channel c's
# stats over its contiguous region [c*NSPD,(c+1)*NSPD)  (NSPD = N*H*W*D).
#
# The apply pass is a FIXED grid of 256 programs looping tiles with
# tl.num_programs(0)  (the prescribed large-elementwise pattern; grid 256 is
# far below the NPU 65535 coreDim limit).  Zero-OOB identity: the output linear
# index o = ((i*C+j)*H+kk)*W*D+sp maps to
#   src = sj*NSPD + si*(H*W*D) + skk*(W*D) + sp ,  (si,sj,skk)=(i-k)%N,(j-k)%C,(kk-k)%H
# which is INSIDE [0,total) IFF o is INSIDE [0,total)  (a permuted in-range
# (si,sj,skk) tuple).  Hence tl.load(Xp+src) needs NO mask.  Per-element index
# math is kept minimal (sp=offs%(W*D), cb=offs//(W*D), kk=cb%H, j=cb%C,
# i=cb//(H*C)); only +/- and %N/%C/%H touch the small tuple.
# ---------------------------------------------------------------------------


@triton.jit
def _channel_stats_kernel(
    Xp, Mean_p, Var_p,
    NSPD,               # N * H * W * D  (contiguous region of one input channel)
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    base = c.to(tl.int64) * NSPD
    count = tl.cast(NSPD, tl.float32)

    offs = base + tl.arange(0, BLOCK)
    m = tl.arange(0, BLOCK) < NSPD
    v = tl.load(Xp + offs, mask=m)
    s = tl.sum(v)
    ss = tl.sum(v * v)

    mu = s / count
    var = ss / count - mu * mu          # biased (ddof=0)

    tl.store(Mean_p + c, mu)
    tl.store(Var_p + c, var)


@triton.jit
def _roll_bn_apply_kernel(
    Xp, Yp, Mean_p, Var_p,
    Gamma_p, Beta_p,
    N, C, H, W, D, k,
    NSPD,               # N * H * W * D
    WHD,               # H * W * D
    HC,                # H * C
    eps,
    BLOCK: tl.constexpr,
):
    total = N * C * H * W * D
    nprog = tl.num_programs(0)
    pid0 = tl.program_id(0)
    o = pid0 * BLOCK
    stride = BLOCK * nprog

    while o < total:
        offs = o + tl.arange(0, BLOCK)
        m = offs < total

        # decompose output linear index into (i, j, kk, sp)
        sp = offs % (W * D)
        cb = offs // (W * D)
        kk = cb % H
        cb = cb // H
        j = cb % C
        i = cb // HC

        # source coordinates (roll direction out = in - k, only N,C,H shifted)
        si = (i - k) % N
        sj = (j - k) % C
        skk = (kk - k) % H

        # zero-OOB source address of x[si, sj, skk, sp]
        src = sj.to(tl.int64) * NSPD + si * WHD + skk * (W * D) + sp

        # output channel j's batch stats == input channel sj's batch stats
        mu = tl.load(Mean_p + sj, mask=m)
        var = tl.load(Var_p + sj, mask=m)
        xv = tl.load(Xp + src)              # in-bounds by construction; no mask
        gamma = tl.load(Gamma_p + j, mask=m)
        beta = tl.load(Beta_p + j, mask=m)

        rstd = tl.rsqrt(var + eps)
        yv = (xv - mu) * rstd * gamma + beta

        tl.store(Yp + offs, yv, mask=m)
        o += stride


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        bn = self.batchnorm
        x = x.contiguous()
        N, C, H, W, D = x.shape
        k = self.roll_amount
        eps = bn.eps
        NSPD = N * H * W * D            # contiguous region of one input channel
        WHD = H * W * D
        numel = N * C * H * W * D
        out = torch.empty_like(x)

        dev = x.device
        mean = torch.empty(C, device=dev, dtype=torch.float32)
        var = torch.empty(C, device=dev, dtype=torch.float32)

        # ---- pass 1: per-input-channel batch mean / biased var over (N,H,W,D) ----
        BLOCK_R = 1024
        _channel_stats_kernel[(C,)](
            x, mean, var,
            NSPD,
            BLOCK=BLOCK_R,
        )

        # ---- pass 2: elementwise roll + normalize + affine ----
        # prescribed large-elementwise pattern: fixed 256-program grid,
        # each program loops its contiguous strided tile via num_programs(0).
        BLOCK_A = 256
        _roll_bn_apply_kernel[(256,)](
            x, out, mean, var,
            bn.weight, bn.bias,
            N, C, H, W, D, k,
            NSPD, WHD, H * C, eps,
            BLOCK=BLOCK_A,
        )
        return out
