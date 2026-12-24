import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: out = BatchNorm3d(torch.roll(x, shifts=(k,k,k), dims=(0,1,2)))
#
# On a 5-D tensor (N,C,H,W,D), torch.roll(..., dims=(0,1,2)) shifts the FIRST
# three axes: N, C, H  (NOT N,H,W).  Direction: out[p] = in[p - k] (wrapped).
#   rolled[i, j, kk, l, m] = x[(i-k)%N, (j-k)%C, (kk-k)%H, l, m]
# W and D are untouched.
#
# The module is in TRAINING mode -> BatchNorm3d uses per-channel batch stats
# (mean / BIASed var over the (N,H,W,D) axes) with eps=1e-5, then affine:
#   out = (rolled - mu_j) * rsqrt(var_j + eps) * weight_j + bias_j
#
# Because roll is a permutation, for output channel j every rolled value comes
# from input channel j (the C axis is untouched by the roll; only the batch/space
# coordinates N,H,W,D are permuted).  Hence the batch mean/var of output channel
# j equals the batch mean/var of input channel j computed over (N,H,W,D).  That
# per-channel slice is contiguous in memory: addr = j*SPATIAL + s, s in [0, SPATIAL).
# ---------------------------------------------------------------------------


@triton.jit
def _channel_stats_kernel(
    Xp, Sum_p, SumSq_p,
    SPATIAL,          # H*W*D  (contiguous run for one channel)
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    base = c.to(tl.int64) * SPATIAL
    total = SPATIAL

    s = tl.zeros((BLOCK,), dtype=tl.float32)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)

    i = 0
    while i < total:
        offs = base + i + tl.arange(0, BLOCK)
        m = offs < base + total
        v = tl.load(Xp + offs, mask=m)
        acc += v
        acc2 += v * v
        i += BLOCK

    tl.atomic_add(Sum_p + c, tl.sum(acc))
    tl.atomic_add(SumSq_p + c, tl.sum(acc2))


@triton.jit
def _roll_bn_apply_kernel(
    Xp, Yp, Mean_p, Var_p,
    Gamma_p, Beta_p,
    N, C, H, W, D, k,
    SPATIAL,           # H*W*D
    eps,
    BLOCK: tl.constexpr,
):
    nprog = tl.num_programs(0)
    total = N * C * H * W * D

    for base in tl.range(0, total, BLOCK * nprog):
        offs = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total

        m = offs % D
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

        # address of x[si, sj, skk, l, m]
        src = sj * SPATIAL + si * SPATIAL + skk * (W * D) + l * D + m

        # batch stats of output channel j == stats of input channel j
        mu = tl.load(Mean_p + j, mask=mask)
        var = tl.load(Var_p + j, mask=mask)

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
        SPATIAL = H * W * D
        numel = N * C * H * W * D
        out = torch.empty_like(x)

        dev = x.device
        sumbuf = torch.zeros(C, device=dev, dtype=torch.float32)
        sqbuf = torch.zeros(C, device=dev, dtype=torch.float32)

        # ---- pass 1: per-channel batch mean / biased var over (N,H,W,D) ----
        BLOCK_R = 1024
        _channel_stats_kernel[(C,)](
            x, sumbuf, sqbuf,
            SPATIAL,
            BLOCK=BLOCK_R,
        )
        count = float(N * SPATIAL)
        mean = sumbuf / count
        var = sqbuf / count - mean * mean          # biased (ddof=0)

        # ---- pass 2: elementwise roll + normalize + affine ----
        BLOCK_A = 256
        grid = (128,)                   # 128 * 256 = 32768 lanes (< 65535)
        _roll_bn_apply_kernel[grid](
            x, out, mean, var,
            bn.weight, bn.bias,
            N, C, H, W, D, k,
            SPATIAL, eps,
            BLOCK=BLOCK_A,
        )
        return out
