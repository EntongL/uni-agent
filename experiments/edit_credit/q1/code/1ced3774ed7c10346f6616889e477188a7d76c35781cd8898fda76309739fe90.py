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
#   out = (rolled - mu_j) * rsqrt(var_j + eps) * weight_j + bias_j
#
# For output channel j every rolled value is a pure (N,H,W,D) permutation of
# input channel (j-k)%C.  Hence output channel j's batch mean/var == input
# channel (j-k)%C's batch mean/var over (N,H,W,D).  We compute the stats of
# every input channel c over its own contiguous region [c*SPATIAL,
# (c+1)*SPATIAL)  (SPATIAL = N*H*W*D).  A single contiguous reduction gives
# both the sum and the sum-of-squares, with no cross-program atomics.
# ---------------------------------------------------------------------------


@triton.jit
def _channel_stats_kernel(
    Xp, Mean_p, Var_p,
    NSPD,               # N * H * W * D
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
    NSPD,               # N * H * W * D  (full region of one input channel)
    eps,
    BLOCK: tl.constexpr,
):
    nprog = tl.num_programs(0)
    total = N * C * H * W * D

    for base in tl.range(0, total, BLOCK * nprog):
        offs = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total

        # decompose output linear index into (i, j, kk, l, m)
        m_ = offs % D
        t = offs // D
        l = t % W
        t = t // W
        kk = t % H
        t = t // H
        j = t % C
        i = t // C

        # source coordinates (roll direction out = in - k, only N,C,H shifted)
        si = (i - k) % N
        sj = (j - k) % C
        skk = (kk - k) % H

        # address of x[si, sj, skk, l, m]; sj*NSPD is the input-channel base,
        # si*H*W*D + skk*W*D + l*D + m is the in-channel offset
        src = sj.to(tl.int64) * NSPD + si * (H * W * D) + skk * (W * D) + l * D + m_

        # output channel j's batch stats == input channel sj's batch stats
        mu = tl.load(Mean_p + sj, mask=mask)
        var = tl.load(Var_p + sj, mask=mask)

        xv = tl.load(Xp + src, mask=mask)
        gamma = tl.load(Gamma_p + j, mask=mask)
        beta = tl.load(Beta_p + j, mask=mask)

        rstd = tl.rsqrt(var + eps)
        yv = (xv - mu) * rstd * gamma + beta

        tl.store(Yp + offs, yv, mask=mask)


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
        BLOCK_A = 256
        grid = (128,)                   # 128 * 256 = 32768 lanes (< 65535)
        _roll_bn_apply_kernel[grid](
            x, out, mean, var,
            bn.weight, bn.bias,
            N, C, H, W, D, k,
            NSPD, eps,
            BLOCK=BLOCK_A,
        )
        return out
