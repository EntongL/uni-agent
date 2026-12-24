import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference (Model) is a two-stage pipeline:
#
#   y = F.group_norm( BatchNorm2d(x, running_mean, running_var, eps=1e-5), num_groups )
#
# i.e. an affine, running-statistics BatchNorm2d in *eval* mode followed by
# GroupNorm (num_groups groups, weight=1, bias=0, eps=1e-5).
#
# Over a contiguous (N, C, H, W) tensor, GroupNorm's channel groups are
# contiguous spans: group g owns flat elements [g*chpg*HW*N, (g+1)*chpg*HW*N)
# of size M = chpg*HW*N, so the group mean/var are reductions over one
# contiguous range.  BatchNorm2d (eval) is a per-channel affine map using the
# running stats.  Both are affine-in-x, so the whole operator is computed by
# Triton in two passes over the tensor:
#
#   pass A: per-group sum / sumsq of x (group statistics, no cross-group
#           reduction, no atomics)
#   pass B: per-element y = (bn2d(x) - gmu) / gstd, where bn2d uses the
#           channel running stats and (gmu, gstd) use the group stats
#
# No aten op remains in the operator path.
# ---------------------------------------------------------------------------


@triton.jit
def _gn_sum(
    x_ptr, gsum_ptr, gssq_ptr,
    span, M,
    BLOCK: tl.constexpr,
):
    # one program per group g; span = M = chpg*HW*N is contiguous
    g = tl.program_id(0)
    base = x_ptr + g * span
    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    for off in tl.range(0, span, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        v = tl.load(base + offs, mask=offs < span, other=0.0).to(tl.float32)
        s1 += tl.sum(v)
        s2 += tl.sum(v * v)
    tl.store(gsum_ptr + g, s1)
    tl.store(gssq_ptr + g, s2)


@triton.jit
def _gn_apply(
    x_ptr, rm_ptr, rv_ptr, gsum_ptr, gssq_ptr, out_ptr,
    HW, N, chpg, M,
    BN_EPS: tl.constexpr,
    GN_EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # one program per output channel c; span = HW*N is contiguous
    c = tl.program_id(0)
    g = c // chpg
    span = HW * N
    base = x_ptr + c * span
    obase = out_ptr + c * span

    # ---- group (GroupNorm) statistics over the whole group span ----
    G1 = tl.load(gsum_ptr + g)
    G2 = tl.load(gssq_ptr + g)
    invM = 1.0 / M
    gmu = G1 * invM
    gvar = G2 * invM - gmu * gmu
    gvar = tl.maximum(gvar, 0.0)
    gstd = tl.sqrt(gvar + GN_EPS)

    # ---- channel (BatchNorm2d eval) statistics from running stats ----
    rm_c = tl.load(rm_ptr + c)
    rv_c = tl.load(rv_ptr + c)
    bnstd = tl.sqrt(rv_c + BN_EPS)

    # ---- y = group_norm( bn2d(x) ) ----
    for off in tl.range(0, span, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        v = tl.load(base + offs, mask=offs < span, other=0.0).to(tl.float32)
        y = (v - rm_c) / bnstd
        y = (y - gmu) / gstd
        tl.store(obase + offs, y, mask=offs < span)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.num_groups = num_groups
        self.bn_eps = self.batchnorm.eps
        self.gn_eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        chpg = C // self.num_groups
        span = HW * N
        M = chpg * span

        out = torch.empty_like(x)
        if C == 0 or HW == 0:
            out.copy_(x)
            return out

        gsum = torch.empty(self.num_groups, device=x.device, dtype=torch.float32)
        gssq = torch.empty(self.num_groups, device=x.device, dtype=torch.float32)

        BLOCK = 1024
        if span < BLOCK:
            BLOCK = max(1, triton.next_power_of_2(span))
        if M < BLOCK:
            BLOCK = max(1, triton.next_power_of_2(M))

        _gn_sum[(self.num_groups,)](
            x, gsum, gssq, span, M, BLOCK=BLOCK,
        )
        _gn_apply[(C,)](
            x,
            self.batchnorm.running_mean,
            self.batchnorm.running_var,
            gsum, gssq, out,
            HW, N, chpg, M,
            BN_EPS=self.bn_eps,
            GN_EPS=self.gn_eps,
            BLOCK=BLOCK,
        )
        return out
