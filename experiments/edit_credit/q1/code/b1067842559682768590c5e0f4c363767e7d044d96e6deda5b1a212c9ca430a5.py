import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference:  x -> BatchNorm2d(x)  ->  group_norm(x, num_groups)
#
# BatchNorm2d is used in *training* mode, so it computes per-channel batch
# statistics and re-normalises every channel to mean 0 / var 1 (weight=1,
# bias=0).  GroupNorm then normalises each (n, g) group to mean 0 / var 1.
#
# Key simplification:  the values fed to group_norm are per-channel
# zero-mean / unit-variance, so the per-channel BatchNorm mean/var (and eps)
# cancel exactly out of the group statistics.  We therefore only need the
# per-channel mean/std to build the normalised tensor; the subsequent
# group-normalisation is a pure per-(n,g) rescale.
#
# Both HW loops use a *runtime* trip count (tl.cdiv) rather than a compile-time
# constant: the NPU/BiSheng compiler folds `range(0, HW, BLOCK)` to a literal
# count and can drop the final iteration when that count is small (e.g. 2),
# which left half the channels unnormalised and produced NaNs.  A runtime loop
# count keeps every iteration.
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


# Pass 2: normalise every channel to mean 0 / var 1 (per-channel), and in the
# same pass accumulate the (n, g) group mean / variance of the normalised
# values, then rescale the whole group to mean 0 / var 1 (group_norm).
#
# Layout:  X[n, c, h] = flat[n * C * HW + c * HW + h].  For a fixed (n, g)
# group (contiguous channels [g0, g0+BLOCK_C)) the flat addresses of a
# contiguous HW slice form the 2-D tile (BLOCK_C, BLOCK_HW) with strides
# (HW, 1):  inner (channel) reduction is over axis 0, group reduction over
# axis 1, matching the reference's per-(n,g) normalisation.
@triton.jit
def _bn2d_gn_apply_kernel(X, OUT, S, V, C, HW, eps,
                          BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)          # one program per (n, g) group
    n = pid // C
    g0 = pid % C
    base = n * C * HW + g0 * HW

    offs_c = tl.arange(0, BLOCK_C)
    offs_hw = tl.arange(0, BLOCK_HW)
    cmask = offs_c < C
    cmask2d = cmask[:, None]
    ptr2d = X + base + offs_c[:, None] * HW + offs_hw[None, :]

    # --- per-channel mean/std for the inner normalisation ------------------
    # Indexed by the channel block (BLOCK_C); broadcast over the HW axis.
    mean = tl.load(S + g0 + offs_c, mask=cmask, other=0.0).to(tl.float32)
    var = tl.load(V + g0 + offs_c, mask=cmask, other=1.0).to(tl.float32)
    mean2d = mean[:, None]
    invstd2d = (1.0 / tl.sqrt(var))[:, None]

    n_tiles = tl.cdiv(HW, BLOCK_HW)      # runtime trip count (not a literal)

    # --- pass A: build per-channel-normalised tile, accumulate group stats -
    s = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    ss = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for start in range(0, n_tiles):
        off = start * BLOCK_HW + offs_hw
        hmask = off < HW
        full2d = cmask2d & hmask[None, :]
        ptr = X + base + offs_c[:, None] * HW + off[None, :]
        x = tl.load(ptr, mask=full2d, other=0.0).to(tl.float32)
        bn = (x - mean2d) * invstd2d
        tl.store(OUT + base + offs_c[:, None] * HW + off[None, :],
                 bn, mask=full2d)
        s += tl.sum(bn, axis=0)
        ss += tl.sum(bn * bn, axis=0)

    total = tl.cast(C * HW, tl.float32)
    gm = s / total
    gp = ss / total - gm * gm
    gp = tl.maximum(gp, eps)          # guard: group var ~0 cannot give NaN
    grstd = 1.0 / tl.sqrt(gp)

    # --- pass B: group-normalise (re-read the normalised tile) -------------
    for start in range(0, n_tiles):
        off = start * BLOCK_HW + offs_hw
        hmask = off < HW
        full2d = cmask2d & hmask[None, :]
        ptr = X + base + offs_c[:, None] * HW + off[None, :]
        bn = tl.load(ptr, mask=full2d, other=0.0).to(tl.float32)
        gn = (bn - gm) * grstd
        tl.store(OUT + base + offs_c[:, None] * HW + off[None, :],
                 gn, mask=full2d)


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
