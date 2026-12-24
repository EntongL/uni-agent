import torch
import triton
import triton.language as tl


@triton.jit
def _cs_sort_v8(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    om = tl.arange(0, BM)
    on = tl.arange(0, BN)
    mm = om < M
    mn = on < N
    m2 = mm[:, None] & mn[None, :]

    x = tl.load(X + om[:, None] * N + on[None, :], mask=m2, other=0.0)
    cs = tl.cumsum(x, axis=0)

    # Manual ascending sort along dim 0 (rows) via insertion sort.
    # tl.sort has no axis kwarg on this backend and transposed stores are
    # rejected, so sort the [m, n] tile directly along axis 0.
    # Avoid cross-axis broadcasting: extract rows with full-2D masks and
    # build every comparison from full-2D tensors.
    z = tl.zeros_like(cs)
    for i in tl.static_range(1, BM):
        # row_i: full [BN] vector of cs[i, :]
        row_i = tl.sum(tl.where(om[:, None] == i, cs, z), axis=0)
        # less: [BN] count of rows above i that are < row_i
        less = tl.sum(tl.where((om[:, None] < i) & (cs < row_i), z, 1.0), axis=0)
        # rank: scalar (single element)
        rank = tl.sum(tl.where(om[:, None] == i, less, z), axis=0)
        # row_rank: full [BN] vector of cs[rank, :]
        row_rank = tl.sum(tl.where(om[:, None] == rank, cs, z), axis=0)
        cs = tl.where(om[:, None] == i, row_rank, cs)

    tl.store(OUT + om[:, None] * N + on[None, :], cs, mask=m2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        _cs_sort_v8[(1, 1)](x, out, M, N, BM=BM, BN=BN)
        return out
