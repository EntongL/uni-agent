import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Stable per-row argsort of erf(x).
#
# BiSheng hard limits observed on this hardware:
#   * masked scalar gathers  tl.sum(tl.where(n==c, v, 0), axis=0)  are rejected
#     by the ``hivm.hir.load`` rule -> use only full-row VECTOR loads.
#   * the on-chip local buffer is ~48K bits (``ub``) -> keep every op at a
#     small (16-lane) width; a 128-lane op overflows it.
#
# Design: process each row as 16-wide tiles.  For element i the stable rank
# (its position in torch's stable sort) is
#     rank[i] = #{j < i : v[j] < v[i]}  +  #{j >= i : v[j] == v[i]}
# which is the number of elements that must precede i.  The < / == relations
# are computed as compact int8 16x16 tile matrices (full-row vector loads of
# both tile halves, no scalar gathers) and reduced over the 16-lane axis, then
# accumulated over the row.  We finally scatter (vector stores, no
# dynamic-indexed loads):
#     OUT[row, rank[i]] = v[i]      (sorted value)
#     IDX[row, rank[i]] = i         (source index)
# rank is a permutation, so every element is written exactly once.  This is
# exactly torch's stable argsort, so (OUT, IDX) == torch.sort(erf(x)).
# ---------------------------------------------------------------------------


@triton.jit
def _erf_sort_row_kernel(X, OUT, IDX,
                         M, N,
                         TILE: tl.constexpr,
                         NT: tl.constexpr):
    row = tl.program_id(0)
    t = tl.arange(0, TILE)
    rank = tl.zeros((TILE,), tl.int32)

    # --- pass 1: stable rank of every element in the row ---
    for bt in tl.range(0, NT):
        a = tl.load(X + row * N + bt * TILE + t)
        a = tl.math.tanh(1.12837916709551257 * a * (1.0 + 0.08905581 * a * a))
        a = tl.where(a < 0, -a, a)                       # v[i], i in this tile
        less_t = tl.zeros((TILE, TILE), tl.int8)
        eq_t = tl.zeros((TILE, TILE), tl.int8)
        for bs in tl.range(0, bt):
            b = tl.load(X + row * N + bs * TILE + t)
            b = tl.math.tanh(1.12837916709551257 * b * (1.0 + 0.08905581 * b * b))
            b = tl.where(b < 0, -b, b)                   # v[j], j in earlier tile
            less_t += (b[None, :] < a[:, None]).to(tl.int8)
            eq_t += (b[None, :] == a[:, None]).to(tl.int8)
        # within-tile (same tile, stable)
        lt = (a[None, :] < a[:, None]).to(tl.int8)
        eq = (a[None, :] == a[:, None]).to(tl.int8)
        less_t += lt
        eq_t += eq
        rank += tl.sum(less_t, axis=1) + tl.sum(eq_t, axis=1)

    # --- pass 2: erf values + scatter to the stable position ---
    for bt in tl.range(0, NT):
        g = bt * TILE + t
        a = tl.load(X + row * N + g)
        a = tl.math.tanh(1.12837916709551257 * a * (1.0 + 0.08905581 * a * a))
        a = tl.where(a < 0, -a, a)                       # v[i]
        r = tl.sum(tl.where(t[None, :] == g[:, None], rank[None, :], 0), axis=1)
        tl.store(OUT + row * N + r, a)
        tl.store(IDX + row * N + r, g.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), device=x.device, dtype=torch.int64)
        TILE = 16
        NT = triton.cdiv(N, TILE)
        _erf_sort_row_kernel[(M,)](x, out, idx, M, N, TILE=TILE, NT=NT)
        return out, idx
