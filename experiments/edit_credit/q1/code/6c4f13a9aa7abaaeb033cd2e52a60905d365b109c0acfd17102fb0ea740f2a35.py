import torch
import triton
import triton.language as tl


@triton.jit
def _cs_sort_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    mm = om < M
    mn = on < N
    m2 = mm[:, None] & mn[None, :]

    # Load the [M, N] tile and take the inclusive cumulative sum along dim 0.
    x = tl.load(X + om[:, None] * N + on[None, :], mask=m2, other=0.0)
    cs = tl.cumsum(x, axis=0)

    # Rank-based ascending sort of cs along dim 0 (rows).
    # For each row i, rank(i) = number of rows j with cs[j] < cs[i]
    # (ties broken by j < i so the result is a stable permutation, matching
    # torch.sort).  The value placed at row i is cs[rank(i)].
    #
    # Every tl.where condition below is a full [BM, BN] tensor (built from
    # 2-D masks), so no 1-D/2-D broadcast is ever required.  The sorted
    # result is accumulated into a fresh tensor; cs is never mutated in
    # place, so the rank comparisons always read the original values.
    z = tl.zeros_like(cs)
    out = tl.zeros_like(cs)
    for i in tl.static_range(BM):
        # row_i: [BN] vector holding cs[i, :] (0 elsewhere).
        row_i = tl.sum(tl.where(om[:, None] == i, cs, z), axis=0)
        # less: [BN] count of rows j with cs[j] < cs[i] (ties broken by j < i).
        less = tl.sum(tl.where((om[:, None] < i) & (cs < row_i[None, :]), z, 1.0), axis=0)
        # rank: [BN] vector of the per-column rank of row i.
        rank = tl.sum(tl.where(om[:, None] == i, less, z), axis=0)
        # row_rank: [BN] vector holding cs[rank, :].
        row_rank = tl.sum(tl.where(om[:, None] == rank, cs, z), axis=0)
        # Place row_rank into row i of the output.
        out = tl.where(om[:, None] == i, row_rank[None, :], out)

    tl.store(OUT + om[:, None] * N + on[None, :], out, mask=m2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        _cs_sort_kernel[(1, 1)](x, out, M, N, BM=BM, BN=BN)
        return out
