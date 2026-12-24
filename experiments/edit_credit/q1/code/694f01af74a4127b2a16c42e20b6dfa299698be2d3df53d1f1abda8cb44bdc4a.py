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

    # Loop-free ascending sort of cs along dim 0 (rows) via a rank matrix.
    #
    # For every pair of rows (i, j) and every column n, define
    #     less[i, j, n] = 1  iff  cs[j, n] < cs[i, n]  (ties broken by j < i)
    # so that rank[i, n] = sum_j less[i, j, n] is the ascending rank of row i
    # (0 = smallest).  The value that belongs at row i is cs[rank[i, n], n].
    #
    # Every tl.where condition below is a full 3-D tensor built from 3-D
    # masks, so no 1-D/2-D broadcast is ever required.  There is no Python
    # loop and no tl.sum-based row extraction, so the result is a single
    # expression tree the backend can evaluate directly.
    #
    #   cs_i  : [BM, 1, BN]  = cs[i, n]
    #   cs_j  : [1, BM, BN]  = cs[j, n]
    #   om_i  : [BM, 1, 1]   = i
    #   om_j  : [1, BM, 1]   = j
    cs_i = cs[:, None, :]
    cs_j = cs[None, :, :]
    om_i = om[:, None, None]
    om_j = om[None, :, None]

    # less[i, j, n] = 1 iff (cs[j, n] < cs[i, n]) or (equal and j < i).
    less = tl.where((cs_j < cs_i) | ((cs_j == cs_i) & (om_j < om_i)), 1.0, 0.0)
    # rank[i, n] = number of rows j that sort before row i.
    rank = tl.sum(less, axis=1)  # [BM, BN]

    # Gather cs[rank[i, n], n] for every (i, n) with a full 3-D mask.
    #   rank_i : [BM, 1, BN] = rank[i, n]
    #   om_j   : [1, BM, 1]  = j
    #   cs_j   : [1, BM, BN] = cs[j, n]
    rank_i = rank[:, None, :]
    gather = tl.sum(tl.where(om_j == rank_i, cs_j, 0.0), axis=1)  # [BM, BN]

    tl.store(OUT + om[:, None] * N + on[None, :], gather, mask=m2)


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
