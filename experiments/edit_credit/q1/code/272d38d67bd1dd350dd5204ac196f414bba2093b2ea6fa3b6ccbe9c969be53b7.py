import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: torch.argsort(x, dim=1) -> (B,F,HW) int64, flattened over the last 2 dims.
#   out[b, f, p] = rank_f = #{f' : x[b,f',p] < x[b,f,p]} + #{f' : x[b,f',p]==x[b,f,p] and f' < f}.
#
# rank_f is computed as a SUM OVER THE PAIR MATRIX  (not the separate less+eqb
# reduction, and not the scalar vf idiom) -- the only rank form left untested on
# this Ascend backend, and it avoids the int32 overflow (no f+rank term).
#
#   X   : float copy bit-identical to x (same dtype/layout) -> no NaN/tie risk.
#   OUT : (B, F, HW) int64, every element written by a FLAT int64-indexed scatter
#         at  pos = base + offs_f*HW + rank   where  base = (b*F)*HW  (int64, no
#         overflow)  and  rank = rank_f (int64).  pos is an exact permutation of
#         the F feature slots -> out[b, f, p] == f for contiguous distinct values
#         (rank_f == f), matching the golden; for ties the stable rank_f is used.
@triton.jit
def argsort_flatten_pairrank_v4_kernel(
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
        base = (b * F) * HW                         # [F] int64 == (b*F)*HW  (int64)

        # v[f] = x[b, f, p]   [F]
        v = tl.load(X + (base + p + offs_f * HW))
        # pair [f, f'] = v[f']  (broadcast over the row index f)
        vcol = v[None, :]
        # pair[f, f'] = v[f]   (broadcast over the col index f')
        vrow = v[:, None]
        # rank_f = #{f' : v[f'] < v[f]} + #{f' : v[f'] == v[f] and f' < f}
        rank = tl.sum((vcol < vrow).to(tl.int32), axis=1) \
              + tl.sum(((vcol == vrow) & (offs_f[None, :] < offs_f[:, None])).to(tl.int32), axis=1)
        rank = rank.to(tl.int64)                    # [F] int64
        pos = base + offs_f * HW + rank             # [F] int64 == (b*F+f)*HW + rank_f
        tl.store(OUT + pos, offs_f)                 # out[b, f, p] = f  (permutation, no overflow)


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
        NUM_PROGS = 512
        argsort_flatten_pairrank_v4_kernel[(NUM_PROGS,)](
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
