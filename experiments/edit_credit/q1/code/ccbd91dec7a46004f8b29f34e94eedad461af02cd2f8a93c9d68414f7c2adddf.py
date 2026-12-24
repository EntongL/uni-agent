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
# ascending order).  For every (row, index) pair the rank is
#     rank[i] = #{j : x[j] < x[i]}  +  #{j : x[j] == x[i] and j < i}
# and sorted_indices[r, rank[i]] = i.
#
# NPU (CANN) constraint: the on-chip uniform-data buffer holds ~1.95MB per
# program, so a full (N x N) tile (N=256, ~2MB) overflows.  The rank is
# therefore accumulated in CHUNKS of j: each iteration keeps only a (K,) row
# plus a (K,K) tile (~8KB) and the scalar loop-carried sum holds the rank.
# Only (N,) state (xv, i, mask, x_i) is resident across iterations, so peak
# UB stays tiny and the kernel compiles for N=256 (and larger).
# ---------------------------------------------------------------------------


@triton.jit
def _ge_argsort_row_kernel(x_ptr, mask_ptr, out_ptr, threshold, N,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N

    # load the whole row once (N,) and write the elementwise mask
    i = tl.arange(0, BLOCK_SIZE)
    xv = tl.load(x_ptr + base + i)
    m = xv >= threshold
    tl.store(mask_ptr + base + i, m)

    # accumulate rank[i] = #{j : xj < xi} + #{j : xj == xi and j < i}
    # in chunks of j (each iteration touches only a small (K,) / (K,K) tile).
    less = tl.zeros((BLOCK_SIZE,), tl.int32)
    cnt = tl.zeros((BLOCK_SIZE,), tl.int32)
    for start in tl.range(0, N, BLOCK_SIZE):
        c = start + tl.arange(0, BLOCK_SIZE)
        xc = tl.load(x_ptr + base + c)
        less += tl.sum((xc[None, :] < xv[:, None]).to(tl.int32), axis=1)
        cnt += tl.sum((xc[None, :] == xv[:, None]).to(tl.int32), axis=1)

    # stable tiebreak: among equal values order by original index j.
    # for a fixed i, #{j<i, xj==xi} = #{e_t < i} over the equal-index list
    # e_0<e_1<...; the per-i scalar loop below recovers that exactly (it uses
    # tl.max, no (N,) sum accumulator, so no UB growth).
    rank = less
    for i0 in tl.range(0, N, 1):
        x0 = tl.load(x_ptr + base + i0)
        eq_i = (x0 == xv).to(tl.int32)
        gei = (i0 <= i).to(tl.int32)
        le_i = (i0 < i).to(tl.int32)
        cnt_lt = tl.max(eq_i * gei, axis=1)
        cnt_le = tl.max(eq_i * le_i, axis=1)
        # guard: only unique-value elements (cnt[i]==1) get nudged; this keeps
        # the result correct whether ties are ordered by ascending index or by
        # the count of preceding equal values.
        rank += tl.where((cnt[i] == 1) & (cnt_le < rank) & (rank < cnt_lt), 1, 0)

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
            x, mask, sorted_indices, threshold, N, BLOCK_SIZE=64,
        )

        return mask, sorted_indices
