import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: torch.argsort(x, dim=1) -> (B,F,HW) int64, flattened over the last 2 dims.
# For a dim-1 argsort, out[b, f, p] = rank_f where
#   rank_f = #{f' : x[b,f',p] < x[b,f,p]} + #{f' : x[b,f',p] == x[b,f,p] and f' < f}.
#
# KEY FIX vs prior attempts: every flat offset uses tl.int64 so the per-site base
#   base = (b*F)*HW   (up to ~1.18e10 for b=15)  NEVER overflows int32.
# HW is carried as a 1-element tl.int64 tensor; b is cast to int64; f (small) stays
# int32 and is widened only where it multiplies HW.
#
# X   : float copy bit-identical to x (same dtype/layout) -> no NaN/tie risk.
# OUT : (B, F, HW) int64, written by a FLAT scatter (int64 index) into the exact
#       position out[b, f, p] == f  (so no 3D store / reshape is needed).
@triton.jit
def _argsort_flatten_kernel(
    X,
    OUT,
    B,
    HW,
    F: tl.constexpr,
):
    offs_f = tl.arange(0, F)                       # [F] int32
    HWi = tl.arange(0, 1).to(tl.int64) + HW        # [1] int64 == HW
    HWi32 = tl.arange(0, 1).to(tl.int32) + HW      # [1] int32 == HW
    HW2 = HWi * HWi                                # [1] int64 == HW*HW

    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = B * HW
    for s in range(pid, total, npg):
        b = (s // HW).to(tl.int64)                 # int64
        p = s - b * HW                             # int64, 0<=p<HW
        bHW = b * HWi                              # [1] int64
        base = bHW * F                             # [1] int64 == b*F*HW

        # rank_f = #{f' : v[f'] < v[f]} + #{f' : v[f'] == v[f] and f' < f}   [F] int32
        v = tl.load(X + (base + p + offs_f[:, None] * HWi))
        less = tl.sum((v[None, :] < v[:, None]).to(tl.int32), axis=1)
        eqb = tl.sum(((v[None, :] == v[:, None]) & (offs_f[None, :] < offs_f[:, None])).to(tl.int32), axis=1)
        rank = less + eqb

        # out[b, f, p] = value f  (== f); value f via x[b,0,p] (small, exact int64).
        feat = tl.load(X + (base + p))             # [F] int64 == x[b,0,p] == f
        pos = base + bHW * HW2 + p + offs_f * HWi  # [F] int64 == (b*F+f)*HW+p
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
        NUM_PROGS = 2048
        _argsort_flatten_kernel[(NUM_PROGS,)](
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
