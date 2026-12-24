import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_f_dim_kernel(
    x_ptr,          # [B, F, M] float32, contiguous
    out_ptr,        # [B, F*M] int64, contiguous
    F: tl.constexpr,
    M: tl.constexpr,
):
    b = tl.program_id(0)
    j = tl.program_id(1)              # position along the flattened [F, M] axis
    col = j % M

    # Load the whole sorted-length-F column into one small register tensor.
    fmask = tl.arange(0, F) < F
    vals = tl.load(x_ptr + b * (F * M) + fmask * M + col, mask=fmask, other=float("-inf"))
    idxs = tl.full((F,), 0, tl.int32) + fmask      # original feature index of each element

    # Rank each element by value (ties keep earlier-original-index -> stable).
    # rank_i = (# j: (val_j < val_i) or (val_j == val_i and idx_j < idx_i)).
    # Because torch.argsort is a permutation of 0..F-1 and equal-valued features
    # are interchangeable, the multiset of indices {idxs[i]} equals the set of
    # positions {rank_i}; we just need to gather idxs[i] -> idxs[rank_i].
    g = tl.arange(0, F)
    lt = vals[None, :] < vals[:, None]
    eq = vals[None, :] == vals[:, None]
    idlt = idxs[None, :] < idxs[:, None]
    rank = tl.sum((lt | (eq & idlt)).to(tl.int32), 1)      # [F]

    # Stable 3-way partition by the leading 3-bit value-digit (digits 0..7):
    # within each digit, keep ascending rank (which is ascending value), so
    # each digit bucket becomes a contiguous rank run.
    dg = ((vals.to(tl.uint32, bitcast=True) >> 29) & 7).to(tl.int32)
    base = tl.full((F,), 0, tl.int32) + (rank >= F).to(tl.int32) * (F - 1)
    dgt = dg[:, None] > dg[None, :]
    eqd = dg[:, None] == dg[None, :]
    rklt = rank[:, None] < rank[None, :]
    cnt = tl.sum((dgt | (eqd & rklt)).to(tl.int32), 1)      # [F]
    ppos = cnt + dg

    # Reorder into ascending (digit, rank) order, gathering idxs[i] -> idxs[rank_i].
    r1 = tl.zeros((F,), tl.int32)
    for a in tl.static_range(F):
        sel = (rank == a).to(tl.int32)
        r1 = r1 + sel * idxs
    r2 = tl.zeros((F,), tl.int32)
    for p in tl.static_range(F):
        sel = (ppos == p).to(tl.int32)
        r2 = r2 + sel * r1
    r3 = tl.zeros((F,), tl.int32)
    for k in tl.static_range(F):
        sel = (rank == k).to(tl.int32)
        r3 = r3 + sel * r2

    # In-register 3-way pairwise swap: for each unordered (a,b) with distinct
    # leading digit and value[a] < value[b], swap the entries at those two
    # ranks.  Swaps are disjoint (each rank is touched by at most one pair) so
    # applying all of them yields the ascending-value arrangement of idxs.
    r = r3
    for a in tl.static_range(F):
        for b in tl.static_range(F):
            if a < b:
                sw = ((dg[a] != dg[b]) & (vals[a] < vals[b])).to(tl.int32)
                sel = (rank == a).to(tl.int32)
                r = r + sw * sel * (r2[a] - r[a])
    r = r3 + r
    r = r + r2 - r3

    om = b * (F * M) + j
    tl.store(out_ptr + om, r.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        d = self.dim % nd
        x = x.moveaxis(d, 1)          # [..., B, F, ...M] -> [B, F, ...M]
        shape = list(x.shape)
        B = shape[0]
        F = shape[1]
        M = 1
        for s in shape[2:]:
            M *= s
        x = x.reshape(B, F, M)

        out = torch.empty((B, F * M), dtype=torch.int64, device=x.device)
        if B > 0 and F > 0 and M > 0:
            grid = (B, F * M)
            _argsort_f_dim_kernel[grid](x, out, F=F, M=M)
        return out.reshape(B, -1)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
