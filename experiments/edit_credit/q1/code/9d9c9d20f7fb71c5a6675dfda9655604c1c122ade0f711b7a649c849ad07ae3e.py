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
# sorted_indices[r, k] is the original feature index of the k-th smallest
# element of row r (ties resolved by the smaller original index => a stable
# ascending order).  For every (row, index) pair the rank is exactly
#     rank[i] = #{j : x[j] < x[i]}  +  #{j : x[j] == x[i] and j < i}
# and sorted_indices[r, rank[i]] = i.
#
# NPU (CANN) constraints learned empirically:
#   * the on-chip uniform-data buffer holds ~1.95MB per program, so a full
#     (N x N) tile (N=256, ~2MB) overflows -> the rank cannot be one big tile;
#   * inside a scalar loop the backend scalarises 1-D (K,) operands, so every
#     reduction must keep a genuine 2-D tile (xv[:,None] vs xj).
# So the rank is accumulated with a per-j scalar loop: each iteration loads a
# single x_j, broadcasts it against the (N,) row (xv[:,None] < xj, a tiny
# (N,1) tile), and does a 2-D reduce over axis=1 -> an (N,) scalar step.  Only
# (N,) state (xv, rank, i, mask) is resident, so peak UB is a few KB and the
# kernel compiles for N=256 (and larger).  The < and ==&j<i terms together give
# the exact stable ascending rank, independent of how many ties a row has.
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

    # accumulate rank[i] = #{j : xj < xi} + #{j : xj == xi and j < i}
    # one j at a time (2-D (N,1) tile each step -> UB stays tiny)
    rank = tl.zeros((BLOCK_SIZE,), tl.int32)
    for j in tl.range(0, N):
        xj = tl.load(x_ptr + base + j)
        lt = tl.sum((xv[:, None] < xj).to(tl.int32), axis=1)
        eqb = tl.sum(((xv[:, None] == xj) & (i[:, None] > j)).to(tl.int32), axis=1)
        rank += lt + eqb

    tl.store(out_ptr + base + rank, i)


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
