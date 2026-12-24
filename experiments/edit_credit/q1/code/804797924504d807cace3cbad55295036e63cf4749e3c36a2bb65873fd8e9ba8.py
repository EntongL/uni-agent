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
# element of row r (ties resolved by the smaller original index => stable
# ascending order).  For every (row, index) pair the rank is exactly
#     rank[i] = #{j : x[j] < x[i]}  +  #{j : x[j] == x[i] and j < i}
# and sorted_indices[r, rank[i]] = i.  The kernel computes that rank for each
# (row, i) pair with a full (N x N) pairwise comparison and scatters the index
# ``i`` into the rank position.  All arithmetic stays in fp32 so the rank is
# computed from the *exact* fp32 value torch sorts on (no promotion /
# re-rounding that could flip a comparison).
# ---------------------------------------------------------------------------


@triton.jit
def _ge_argsort_row_kernel(x_ptr, mask_ptr, out_ptr, threshold,
                           N: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N

    col = tl.arange(0, N)
    xv = tl.load(x_ptr + base + col)

    # mask = x >= threshold  (elementwise, exact fp32 comparison)
    tl.store(mask_ptr + base + col, xv >= threshold)

    # rank[i] = #{j : xj < xi} + #{j : xj == xi and j < i}
    less = tl.sum((xv[None, :] < xv[:, None]).to(tl.int32), axis=1)
    eq_before = tl.sum(((xv[None, :] == xv[:, None]) & (col[None, :] < col[:, None])).to(tl.int32), axis=1)
    rank = less + eq_before

    tl.store(out_ptr + base + rank, col)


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
            x, mask, sorted_indices, threshold, N,
        )

        return mask, sorted_indices
