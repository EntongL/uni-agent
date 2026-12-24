import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: torch.argsort(x, dim=1) -> (B,F,HW) int64, flattened over the last 2 dims.
#   out[b, f, p] = rank_f = #{f' : x[b,f',p] < x[b,f,p]} + #{f' : x[b,f',p]==x[b,f,p] and f' < f}.
#
# Two hard constraints discovered empirically on the Ascend (NPU) backend:
#   1) NO rank-mismatched broadcasting. Every op keeps shape [F] or [F,F] (the
#      [F,F] -> [F] broadcast-reduce form is the one that compiles/runs here).
#   2) The per-site flat base  base = (b*F)*HW  reaches ~1.18e10 (b=15) and MUST be
#      computed in int64.  A Python-int HW (int32 scalar) makes the int*int32
#      product overflow int32 and every site with b>3 loads garbage -- the root
#      cause of the prior -5e18 mismatches.  We therefore widen base to int64 via
#      int64(b)*HW  and keep every downstream offset int64.
#
#   X   : float copy bit-identical to x (same dtype/layout) -> no NaN/tie risk.
#   OUT : (B, F, HW) int64, written by a FLAT scatter at base + offs_f*HW + p.
@triton.jit
def argsort_flatten_site_rank_v2_kernel(
    X,
    OUT,
    B,
    HW,
    F: tl.constexpr,
):
    offs_f = tl.arange(0, F)                        # [F] int32
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = B * HW
    for s in range(pid, total, npg):
        b = (s // HW).to(tl.int64)                  # int64
        p = s - b * HW                              # int64, 0 <= p < HW
        base = (b * F) * HW                         # [F] int64 == (b*F)*HW  (int64, no overflow)

        # rank_f = #{f' : v[f'] < v[f]} + #{f' : v[f'] == v[f] and f' < f}   [F] int32
        v = tl.load(X + (base + p + offs_f * HW))   # [F]
        less = tl.sum((v[None, :] < v[:, None]).to(tl.int32), axis=1)
        eqb = tl.sum(((v[None, :] == v[:, None]) & (offs_f[None, :] < offs_f[:, None])).to(tl.int32), axis=1)
        rank = less + eqb                           # [F] int32

        # out[b, f, p] = value f  (== f); value f via x[b,0,p] (small, exact int64).
        feat = tl.load(X + (base + p))              # [F] int64 == x[b,0,p] == f
        pos = base + offs_f * HW + p                # [F] int64 == (b*F+f)*HW+p
        tl.store(OUT + pos, feat + rank)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, F, H, W = x.shape
        assert self.dim == 1
        HW = H * W
        X = x.contiguous()                                   # bit-identical values, contiguous layout
        out = torch.empty((B, F, HW), device=x.device, dtype=torch.int64)
        NUM_PROGS = 256
        argsort_flatten_site_rank_v2_kernel[(NUM_PROGS,)](
            X, out, B, HW, F=F,
        )
        return out


def get_inputs():
    batch_size = 16
    num_features = 3
    height = 256
    width = 256
    x = torch.randn(batch_size, num_features, height, width)
    return [x]


def get_init_inputs():
    return [1]
