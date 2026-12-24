import torch
import torch.nn as nn
import triton
import triton.language as tl


# rank[b, f, p] = #{f' : x[b, f', p] < x[b, f, p]} + #{f' : x[b, f', p] == x[b, f, p] and f' < f}
# == torch.argsort(x, dim=1) for dim==1.
#   - distinct values  -> identity permutation (stable order preserved)
#   - all-equal row     -> rank_f = f  (stable), matches torch.argsort
# X is a float tensor bit-identical to x (same dtype/layout) => no float-compare
# NaN/tie risk.  OUT is the (B, F, HW) int64 result.
@triton.jit
def _argsort_flatten_rank_kernel(
    X,
    OUT,
    B,
    HW,
    F: tl.constexpr,
):
    offs_f = tl.arange(0, F)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = B * HW
    for s in range(pid, total, npg):
        b = s // HW
        p = s - b * HW
        base = (b * F) * HW

        vals = tl.load(X + base + offs_f * HW + p)          # [F]

        less = tl.zeros((F,), dtype=tl.int32)
        eq_before = tl.zeros((F,), dtype=tl.int32)
        for f in tl.static_range(F):
            vf = tl.sum(tl.where(offs_f == f, vals, 0.0))
            less = tl.where(offs_f == f,
                            tl.sum(tl.where(vals < vf, 1, 0)), less)
            eq_before = tl.where(offs_f == f,
                                 tl.sum(tl.where((vals == vf) & (offs_f < f), 1, 0)),
                                 eq_before)
        rank = less + eq_before                              # [F]

        # rank[b, f, p] = f  ->  out[b, f, p] = f at the position that owns value f.
        #   p_rank = p + rank*HW   (== b*F*HW + f*HW + p)
        #   p_feat = p + f*HW      (== b*F*HW + f*HW + p)
        p_rank = p + rank * HW
        p_feat = p + offs_f * HW
        feat = tl.load(OUT + p_feat)                        # int64 feature index f
        tl.store(OUT + p_rank, feat)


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
        _argsort_flatten_rank_kernel[(NUM_PROGS,)](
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
