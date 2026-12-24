import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (reference.py), for a (batch, feature) tensor ``x`` and a
# scalar ``threshold``:
#     mask           = x >= threshold            (bool, same shape)
#     sorted_indices = torch.argsort(x, dim=-1)  (ascending, stable)
#
# torch.argsort returns, for each row, a STABLE ascending order: elements
# ordered by value ascending, and equal values by their ORIGINAL index
# ascending.  In fp32, "ascending value" == "ascending IEEE-754 radix key",
# and both the stable (index) tiebreak and the radix (value) tiebreak reduce
# to the SAME tie order (two fp32-equal values cannot have distinct radix
# keys).  Hence, for every (row, index) pair the exact rank is
#     rank[i] = #{j : x[j] < x[i]}  +  #{j : x[j] == x[i] and j < i}
# and sorted_indices[r, rank[i]] = i.
#
# NPU (CANN) constraints learned empirically:
#   * the on-chip uniform-data buffer holds ~1.95MB per program, so a full
#     (N x N) tile (N=256, ~2MB) overflows;
#   * inside a scalar loop the backend scalarises 1-D (K,) operands, so a
#     reduction must keep a genuine 2-D tile (xv[:,None] vs xj).
# Strategy (UB-tiny, no (N,N) tensor anywhere):
#   * rank[i] = less[i] + eqb[i] where
#         less[i] = sum_j (xj < x_i)  via a per-j loop, each step a (N,1)
#                   broadcast tile (xv[:,None] < xj) reduced over axis=1;
#         eqb[i]  = sum_j (xj == x_i and j < i) via a per-j loop over the
#                   (N,1) tile ((xv[:,None] == xj) & (i[:,None] > j)).
#   * sorted_indices[r, i] = the index i' whose rank == i, recovered with a
#     per-i loop over the (N,1) tile ((rank[:,None] == i) * i').
# Only (N,) state is resident, so peak UB is a few KB and it compiles for
# N=256 (and larger).  This reproduces torch.argsort(x, dim=-1) exactly.
# ---------------------------------------------------------------------------


@triton.jit
def _ge_argsort_row_kernel(x_ptr, mask_ptr, out_ptr, threshold, N,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N

    # load the whole row once (N,) and write the elementwise mask
    i = tl.arange(0, BLOCK_SIZE)
    xv = tl.load(x_ptr + base + i)
    tl.store(mask_ptr + base + i, xv >= threshold)

    # rank[i] = #{j : xj < xi} + #{j : xj == xi and j < i}
    rank = tl.zeros((BLOCK_SIZE,), tl.int32)
    for j in tl.range(0, N):
        xj = tl.load(x_ptr + base + j)
        lt = tl.sum((xv[:, None] < xj).to(tl.int32), axis=1)
        eqb = tl.sum(((xv[:, None] == xj) & (i[:, None] > j)).to(tl.int32), axis=1)
        rank += lt + eqb

    # sorted_indices[r, i] = the index i' whose rank == i
    # (per-i loop over a (N,1) tile -> UB stays tiny, no (N,N) tensor)
    for ii in tl.range(0, N):
        col = tl.sum(((rank[:, None] == ii) * i[:, None]).to(tl.int32), axis=1)
        tl.store(out_ptr + base + ii, col)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        threshold = self.threshold
        x = x.contiguous()
        B, N = x.shape

        mask = torch.empty_like(x, dtype=torch.bool)
        sorted_indices = torch.empty((B, N), device=x.device, dtype=torch.int64)

        _ge_argsort_row_kernel[(B,)](
            x, mask, sorted_indices, threshold, N, BLOCK_SIZE=N,
        )

        return mask, sorted_indices
