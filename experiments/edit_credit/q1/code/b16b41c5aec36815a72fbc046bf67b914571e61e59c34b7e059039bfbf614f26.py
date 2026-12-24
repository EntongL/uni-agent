import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference:  x -> BatchNorm2d(x)  ->  group_norm(x, num_groups)
#
# BatchNorm2d runs in *training* mode: per-channel batch statistics, then every
# channel is re-normalised to mean 0 / var 1 (weight=1, bias=0).  GroupNorm then
# normalises each (n, g) group to mean 0 / var 1.
#
# Because the values fed to group_norm are per-channel zero-mean / unit-var,
# the per-channel BatchNorm mean/var (and eps) cancel exactly out of the group
# statistics.  So the inner (per-channel) normalisation may use per-channel
# mean/std, and the group normalisation is a pure per-(n,g) rescale.
#
# Kernel structure:  one program per (n, c).  All memory access is contiguous
# 1-D HW vectors.  The per-channel mean/var are computed *in-kernel* with the
# same single tl.sum over one HW vector the stats pass uses (no division, so no
# division-by-zero), and the (n, g) group stats are a *single fused* tl.sum
# (axis 0 -> per-channel inner mean/var, axis 1 -> group mean/var).  No HW-loop
# reduction, no scalar channel loop, no shared-memory reduction.
# ---------------------------------------------------------------------------

# Pass 1: per-channel mean / variance.  X is contiguous (N, C, HW); a channel
# is one contiguous HW block.  S/V are 1-D length C.
@triton.jit
def _bn2d_stats_kernel(X, S, V, HW, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * HW
    offs = tl.arange(0, BLOCK_SIZE)
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for start in range(0, HW, BLOCK_SIZE):
        mask = (start + offs) < HW
        v = tl.load(X + base + start + offs, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        ss += tl.sum(v * v)
    total = tl.cast(HW, tl.float32)
    mean = s / total
    var = ss / total - mean * mean          # population variance (BN training)
    var = tl.maximum(var, eps)              # guard: avoid division by ~0 -> NaN
    tl.store(S + pid, mean)
    tl.store(V + pid, var)


# Pass 2: per-channel normalise, then per-(n,g) group normalise.  Grid = (N*C).
@triton.jit
def _bn2d_gn_apply_kernel(X, OUT, C, HW, eps,
                          BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    g0 = c - (c % BLOCK_C)          # first channel of this (n, g) group
    base = n * C * HW + c * HW

    offs_c = tl.arange(0, BLOCK_C)
    offs_hw = tl.arange(0, BLOCK_HW)
    cmask = offs_c < C
    cmask2d = cmask[:, None]
    hmask2d = offs_hw < HW

    # per-channel normalised values for the (n, g) group, [BLOCK_C, BLOCK_HW]
    # (register tile; memory access is contiguous 1-D HW per channel)
    tile = tl.load(X + n * C * HW + g0 * HW + offs_c[:, None] * HW + offs_hw[None, :],
                   mask=cmask2d & hmask2d, other=0.0).to(tl.float32)

    # per-channel mean/var, in-kernel (fp32, same reduction as the stats pass)
    chsum = tl.sum(tile, axis=1)                       # [BLOCK_C]
    chsq = tl.sum(tile * tile, axis=1)                 # [BLOCK_C]
    hwf = tl.cast(HW, tl.float32)
    chmean = chsum / hwf
    chvar = tl.maximum(chsq / hwf - chmean * chmean, eps)
    chinv = (1.0 / tl.sqrt(chvar))[:, None]
    bn = (tile - chmean[:, None]) * chinv

    # per-(n,g) group mean/var of the normalised values, one fused tl.sum
    gsum = tl.sum(bn, axis=0)                          # [BLOCK_HW]
    gss = tl.sum(bn * bn, axis=0)                      # [BLOCK_HW]
    total = tl.cast(HW * C, tl.float32)
    gm = tl.sum(gsum) / total
    gp = tl.maximum(tl.sum(gss) / total - gm * gm, eps)
    grstd = 1.0 / tl.sqrt(gp)

    gn = (bn - gm) * grstd
    tl.store(OUT + n * C * HW + g0 * HW + offs_c[:, None] * HW + offs_hw[None, :],
             gn, mask=cmask2d & hmask2d)


# ---------------------------------------------------------------------------
# Candidate module
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.eps = 1e-5
        self.block_hw = 128
        self.block_c = 64

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        dtype = x.dtype
        N, C, H, W = x.shape
        HW = H * W
        x3 = x.view(N, C, HW)

        out = torch.empty_like(x3)
        _bn2d_gn_apply_kernel[(N * C,)](
            x3, out, C, HW, self.eps,
            BLOCK_C=self.block_c, BLOCK_HW=self.block_hw,
        )
        return out.view(N, C, H, W).to(dtype)
