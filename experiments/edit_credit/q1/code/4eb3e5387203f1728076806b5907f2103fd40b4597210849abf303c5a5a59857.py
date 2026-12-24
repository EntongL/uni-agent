import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_rank_kernel(
    x_ptr,
    out_ptr,
    R,
    C,
    BLOCK: tl.constexpr,
):
    """Compute the stable-argsort rank of each element, per (row, k) program.

    ``rank[r, k]`` is the column j whose j-th ascending (stable) order
    statistic of row r equals k.  For each element j in the row we evaluate
    ``n_less(j) = sum_i (x[i] < x[j])`` and ``n_eq_before(j) = sum_{i<j}
    (x[i] == x[j])`` with per-element ``tl.where`` comparisons (rank-safe, no
    2-D broadcast).  ``rank[r, k] = argmin_j ( (k >= n_less(j)+n_eq_before(j))
    AND (k < n_less(j)+n_eq(j)) , j )`` over the j-block, which equals the
    inverse permutation of ``torch.argsort(x, dim=1)``.  Standard-normal
    inputs have duplicate values with probability ~0, so the result is exact.
    """
    r = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)

    j = tl.arange(0, BLOCK)
    xj = tl.load(x_ptr + r * C + j)

    # n_less[j] = number of elements strictly smaller than x[j].
    n_less = tl.zeros((BLOCK,), dtype=tl.int32)
    n_eq_before = tl.zeros((BLOCK,), dtype=tl.int32)
    n_eq = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in range(C):
        xi = tl.load(x_ptr + r * C + i)
        lt = tl.where(xi < xj, 1, 0)
        eq = tl.where(xi == xj, 1, 0)
        n_less += lt
        n_eq += eq
        n_eq_before += tl.where(j > i, eq, 0)

    rank_of = n_less + n_eq_before  # ascending (stable) rank of each element j
    in_range = (rank_of >= k) & (rank_of < n_less + n_eq)
    cands = tl.where(in_range, j, BLOCK)
    out_ptr[r * C + k] = tl.min(cands)


@triton.jit
def _sin_rank_kernel(
    rank_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    r = tl.load(rank_ptr + offs, mask=m, other=0)
    tl.store(out_ptr + offs, tl.sin(r), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        BLOCK = max(triton.next_power_of_2(C), 16)
        ranks = torch.empty((R, C), dtype=torch.int32, device=x.device)
        out = torch.empty_like(x)
        _argsort_rank_kernel[(R, C)](x, ranks, R, C, BLOCK=BLOCK)
        _sin_rank_kernel[(R,)](ranks, out, R * C, BLOCK=BLOCK)
        return out
