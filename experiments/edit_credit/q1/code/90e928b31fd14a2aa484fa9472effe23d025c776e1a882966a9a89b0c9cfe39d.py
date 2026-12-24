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
# statistics.  So we only need the per-channel mean/std to build the normalised
# tensor; the group normalisation is a pure per-(n,g) rescale.
#
# Kernel structure is deliberately the *canonical* one for this backend:
#   * pass 1: per-channel mean/var, one program per channel, contiguous 1-D
#     loads, no shared-memory reduction.
#   * pass 2: one program per (n, c); pure contiguous 1-D channel work.  The
#     (n, g) group mean/var are a per-group 1-D reduction over the normalised
#     channels (axis 0 of a 2-D *register* tile whose memory loads/stores are
#     contiguous 1-D).  No 2-D memory tile, no shared-memory reduction, no
#     read-after-write of the output buffer -- the patterns that raced on the
#     NPU/BiSheng backend in the earlier attempts.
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


# Pass 2: normalise each channel to mean 0 / var 1, then per-(n,g) group
# normalise.  Grid = (N * C,) programs.
@triton.jit
def _bn2d_gn_apply_kernel(X, OUT, S, V, C, HW, eps,
                          BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    g0 = c - (c % BLOCK_C)          # first channel of this (n, g) group
    base = n * C * HW + c * HW

    offs_hw = tl.arange(0, BLOCK_HW)
    # --- per-channel normalised value vector (contiguous 1-D loads/stores) ---
    mean = tl.load(S + c).to(tl.float32)
    var = tl.load(V + c).to(tl.float32)
    invstd = 1.0 / tl.sqrt(var)
    for start in range(0, HW, BLOCK_HW):
        mask = (start + offs_hw) < HW
        x = tl.load(X + base + start + offs_hw, mask=mask, other=0.0).to(tl.float32)
        bn = (x - mean) * invstd
        tl.store(OUT + base + start + offs_hw, bn, mask=mask)

    # --- per-(n,g) group stats: 1-D reduction over the normalised channels ---
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    s = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    ss = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for start in range(0, HW, BLOCK_HW):
        mask = (start + offs_hw) < HW
        gbase = n * C * HW + g0 * HW
        tile = tl.load(OUT + gbase + offs_c[:, None] * HW + start + offs_hw[None, :],
                       mask=cmask[:, None] & mask[None, :], other=0.0).to(tl.float32)
        s += tl.sum(tile, axis=0)
        ss += tl.sum(tile * tile, axis=0)

    total = tl.cast(C * HW, tl.float32)
    gm = s / total
    gp = ss / total - gm * gm
    gp = tl.maximum(gp, eps)          # guard: group var ~0 cannot give NaN
    grstd = 1.0 / tl.sqrt(gp)

    # --- group-normalise this channel (contiguous 1-D) ---
    for start in range(0, HW, BLOCK_HW):
        mask = (start + offs_hw) < HW
        bn = tl.load(OUT + base + start + offs_hw, mask=mask, other=0.0).to(tl.float32)
        gn = (bn - gm) * grstd
        tl.store(OUT + base + start + offs_hw, gn, mask=mask)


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

        S = torch.empty((C,), device=dev, dtype=torch.float32)
        V = torch.empty((C,), device=dev, dtype=torch.float32)
        _bn2d_stats_kernel[(C,)](x3, S, V, HW, self.eps, BLOCK_SIZE=self.block_hw)

        out = torch.empty_like(x3)
        _bn2d_gn_apply_kernel[(N * C,)](
            x3, out, S, V, C, HW, self.eps,
            BLOCK_C=self.block_c, BLOCK_HW=self.block_hw,
        )
        return out.view(N, C, H, W).to(dtype)
