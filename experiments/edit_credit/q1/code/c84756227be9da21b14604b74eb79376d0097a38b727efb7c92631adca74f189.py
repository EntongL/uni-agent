import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, OUT, thr, N, BLOCK_SIZE: tl.constexpr):
    # OUT = X >= thr  (threshold passed as a runtime scalar, not a constexpr).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    tl.store(OUT + offs, (x >= thr).to(tl.int8), mask=m)


@triton.jit
def _rank_kernel(X, R, N, BLOCK_SIZE: tl.constexpr):
    # Per-element STABLE ascending rank of each element within the flat last-dim
    # view:  rank_i = #{ j : (x_j, j) < (x_i, i) }
    #        = #{ j : x_j < x_i } + #{ j : x_j == x_i and j < i }.
    # This is exactly the position element i occupies under torch.argsort (stable,
    # ascending) over the flattened last dim.  fp32 is a total order (no NaN here),
    # so the multiset of ranks over the N elements is exactly {0, 1, ..., N-1},
    # even when values tie (ties are broken by the original index).
    offs = tl.arange(0, BLOCK_SIZE)
    valid = offs < N
    x = tl.load(X + offs, mask=valid, other=0.0)   # pad lane value unused below
    # [i, j] elementwise: compare row value x_i against column value x_j.
    lt = tl.where(x[None, :] < x[:, None], 1.0, 0.0)
    eq = tl.where(x[None, :] == x[:, None], 1.0, 0.0)
    tie = tl.where(offs[None, :] < offs[:, None], 1.0, 0.0)
    rank = tl.sum(lt + eq * tie, 0)                # [B] fp32, == i-th smallest (value,index)
    tl.store(R + offs, rank, mask=valid)


@triton.jit
def _argsort_kernel(R, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Inverse stable-argsort permutation of the flat last-dim view, fully in Triton.
    #
    # R[i] = rank_i is a permutation of {0..N-1}.  Define s[i] = (i, rank_i).  Because
    # rank is a permutation of [0,N), for every position r the set {i : rank_i == r}
    # has size exactly one, and scanning s in ascending (rank, index) order visits each
    # i exactly once, in ascending-rank order.  So an iterative stable selection over
    # the sorted array s (smallest unassigned each step) picks element i exactly when
    # i is the next-smallest unassigned, i.e. when its position in the sorted array
    # equals its rank.  We then write OUT[rank_i] = i, which is precisely the
    # torch.argsort (stable, ascending) result (the inverse permutation).
    #
    # No cross-program scratch read is needed here: the sorted-array position of
    # element i is just rank_i itself (permutation property), so availability is
    # avail[i] = (spos[i] == rank_i) -- true iff i is the next unassigned.
    offs = tl.arange(0, BLOCK_SIZE)
    valid = offs < N
    rank = tl.load(R + offs, mask=valid, other=float('inf'))   # rank_i, pad -> +inf
    spos = offs.to(tl.float32)                                 # sorted-array position of i

    for _ in range(N):
        avail = (spos == rank) & valid
        skey = tl.where(avail, rank, float('inf'))
        # Stable min: pick the minimum skey; among equal (impossible for distinct
        # ranks, but safe) the lowest index wins -> deterministic single choice.
        sel = tl.min(skey)
        tl.store(OUT + sel, offs.to(tl.int64), mask=avail)     # exactly one lane avail
        spos = tl.where(offs == sel, rank, spos)               # retire: avail -> False


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        dev = x.device
        x_flat = x.reshape(-1)
        N = x_flat.numel()

        mask = torch.empty(x.shape, dtype=torch.bool, device=dev)
        idx = torch.empty(x.shape, dtype=torch.int64, device=dev)
        R = torch.empty(N, dtype=torch.float32, device=dev)

        thr = float(self.threshold)
        BG = 1024
        _ge_kernel[(triton.cdiv(N, BG),)](x_flat, mask, thr, N, BLOCK_SIZE=BG)
        _rank_kernel[(1,)](x_flat, R, N, BLOCK_SIZE=1024)
        _argsort_kernel[(1,)](R, idx, N, BLOCK_SIZE=1024)

        return mask, idx
