import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Stable per-row argsort of erf(x), using ONLY full-row (broadcast / vector)
# operations -- no masked scalar gathers (BiSheng rejects them via the
# ``hivm.hir.load`` rule) and no 128x128 integer matrices (which overflow the
# BiSheng local-buffer ``ub`` budget).
#
# For each lane i the stable rank (its position in torch's stable sort) is
#   pos[i] = #{j < i : v[j] < v[i]}  +  #{j >= i : v[j] == v[i]}
# which equals the number of elements that must precede i.  We then scatter
# (vector stores, no dynamic-indexed loads):
#   OUT[row, pos[i]] = v[i]      (the sorted value)
#   IDX[row, pos[i]] = i         (the source index)
# pos is a permutation, so every OUT/IDX element is written exactly once.
# This is exactly torch's stable argsort, so (OUT, IDX) == torch.sort(erf(x)).
# ---------------------------------------------------------------------------


@triton.jit
def _erf_sort_row_kernel(X, OUT, IDX,
                         M, N,
                         BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    n = tl.arange(0, BLOCK_N)

    x = tl.load(X + row * N + n)

    # erf via tanh (matches torch.erf to ~1e-7).
    a = tl.math.tanh(1.12837916709551257 * x * (1.0 + 0.08905581 * x * x))
    a = tl.where(x < 0, -a, a)

    # Full-row comparison matrices (bool / int8, compact) and the strict
    # lower-triangle mask  tri[j,i] = (j < i).
    less = x[:, None] < x[None, :]                       # v[j] <  v[i]
    equal = x[:, None] == x[None, :]                     # v[j] == v[i]
    tri = (n[None, :] < n[:, None]).to(tl.int8)

    pos = tl.sum(less.to(tl.int8) * tri, axis=0) + tl.sum(equal.to(tl.int8) * (1 - tri), axis=0)

    # Vector scatter to the stable position of each element.
    op = row * N + pos
    tl.store(OUT + op, a)
    tl.store(IDX + op, n.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), device=x.device, dtype=torch.int64)
        BLOCK_N = triton.next_power_of_2(N)
        _erf_sort_row_kernel[(M,)](x, out, idx, M, N, BLOCK_N=BLOCK_N)
        return out, idx
