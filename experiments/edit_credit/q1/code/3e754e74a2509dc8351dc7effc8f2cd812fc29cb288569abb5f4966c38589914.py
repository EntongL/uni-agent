import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: torch.argsort(x, dim=1) -> (B,F,HW) int64, flattened over last 2 dims.
# For a dim-1 argsort, out[b, f, p] = rank_f where
#   rank_f = #{f' : x[b,f',p] < x[b,f,p]} + #{f' : x[b,f',p] == x[b,f,p] and f' < f}.
#
# All ops are FULLY VECTORIZED over [F] (no scalar extraction / tl.sum-reduce, no
# per-element int64 pointer arithmetic): this is the only form that reliably
# compiles to a correct int64 store on the Ascend NPU.
#   X   : float copy bit-identical to x (same dtype/layout) -> no NaN/tie risk.
#   OUT : (B, F, HW) int64, written by a FLAT scatter so no 3D store is needed.
@triton.jit
def _argsort_flatten_kernel(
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

        # [F, F] with [f, f'] -> x[b, f', p]
        vals = tl.load(X + (b * F) * HW + p + offs_f[:, None] * HW)
        # [F, F] with [f, f'] -> x[b, f, p]
        v = tl.load(X + (b * F) * HW + p + offs_f[:, None] * HW)

        # rank_f = #{f' : v[f'] < v[f]} + #{f' : v[f'] == v[f] and f' < f}
        less = tl.sum((v[None, :] < v[:, None]).to(tl.int32), axis=1)        # [F]
        eqb = tl.sum(((v[None, :] == v[:, None]) & (offs_f[None, :] < offs_f[:, None])).to(tl.int32), axis=1)
        rank = less + eqb                                                    # [F]

        # out[b, f, p] = value f  (out[b,f,p] == f); convert rank->value via x[b,0,p].
        feat = tl.load(X + (b * F) * HW + p)                                 # [F] == x[b,0,p]
        tl.store(OUT + b * (F * HW) + p + offs_f * HW, feat + rank)          # flat scatter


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
