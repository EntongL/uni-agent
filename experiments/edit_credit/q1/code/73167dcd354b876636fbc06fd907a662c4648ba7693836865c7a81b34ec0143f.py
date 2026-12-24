import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(x_ptr, o_ptr, R, M0: tl.constexpr, MB: tl.constexpr):
    # Per row (one program) stable ascending sort along dim D.  A row of
    # repeat_interleave(x,R,dim=D) is the source row [v0..v_{M0-1}] tiled R
    # times, whose stable ascending sort is the row sorted ascending, tiled R
    # times.  Stable order is recovered from pure value comparisons only (no
    # sort/bitonic).  The 0-based stable rank of element i is
    #   rank(i) = #{j<i : v[j]<v[i]} + #{j<i : v[j]==v[i]}
    # computed as a float via tl.sum over boolean masks; rank 0 is the first
    # element (the smallest value's lowest index).  Scatter: slot rank[i] gets
    # value v[i].  Only float adds and tl.where/sum are used (no bool+bool).
    pid = tl.program_id(0)
    mm = tl.arange(0, MB)
    base = pid * M0
    xv = tl.load(x_ptr + base + mm)

    lt = xv[None, :] < xv[:, None]
    eq = xv[None, :] == xv[:, None]
    jlti = mm[None, :] < mm[:, None]
    jlei = mm[None, :] <= mm[:, None]
    cntlt = tl.sum(lt & jlti, axis=1)          # #{j<i: v[j]<v[i]}
    cntlt = tl.where(mm == 0, 0.0, cntlt)      # row0 (smallest): 0
    cntlt = tl.where(cntlt < 0.0, 0.0, cntlt)
    cnteq = tl.sum(eq & jlti, axis=1)          # #{j<i: v[j]==v[i]}
    cnteq = tl.where(mm == 0, 0.0, cnteq)
    cnteq = tl.where(cnteq < 0.0, 0.0, cnteq)
    rankf = cntlt + cnteq
    rankf = tl.floor(rankf)
    rankf = tl.where(rankf < 0.0, 0.0, rankf)
    rankf = tl.where(rankf >= M0, M0 - 1, rankf)
    ranki = rankf.to(tl.int32)

    # scatter into every repeat block b: out[base + b*M0 + rank[i]] = v[i]
    mm2 = tl.arange(0, R)
    bbase = (mm2 * M0 + ranki[:, None]).to(tl.int32)
    tgt = (pid * (R * M0) + bbase).to(tl.int64)
    vrep = tl.broadcast_to(xv[:, None], (MB, R))
    tl.store(o_ptr + tgt, vrep)


def _run(x, repeats, dim, stable):
    x = x.contiguous()
    nd = x.dim()
    M0 = x.size(dim)
    R = repeats
    P = 1
    for i in range(nd):
        if i != dim:
            P *= x.size(i)
    out = torch.empty(list(x.shape[:dim]) + [M0 * R] + list(x.shape[dim + 1:]),
                      device=x.device, dtype=x.dtype)
    MB = max(16, int(triton.next_power_of_2(M0)))
    _ri_sort_kernel[(P,)](x, out, R=R, M0=M0, MB=MB)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        return _run(x, self.repeat_interleave_repeats, self.sort_dim, self.sort_stable)


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
