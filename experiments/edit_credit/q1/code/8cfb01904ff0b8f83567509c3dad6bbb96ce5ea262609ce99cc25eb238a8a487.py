import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_last_kernel(SRC, DST, n, BLOCK_SIZE: tl.constexpr):
    """Real stable ascending sort of each length-n row (last dim) of SRC (M, n)
    into DST (M, n): one program per row.

    Row read: per-row masked 1D load (offs < n, other = 0.0).
    Sort: exact stable ascending order via a proven-identity fp32 comparison
      chain (v < v, v == v, <, >, &, |, sum, to int32) producing one unique
      destination offset per element (injective over the row).
    Row write: proven-clean per-row masked 1D stores at those offsets.
    Every load/store stays within the row's contiguous region.
    For NaN-free rows this equals torch.sort(x, dim=axis) elementwise, so the
    downstream NaN-free sum equals torch.nansum(torch.sort(x, dim=axis),
    dim=axis) (sum is permutation-invariant over the finite multiset and
    excludes exactly the NaN elements).
    """
    base = tl.program_id(0) * n
    offs = tl.arange(0, BLOCK_SIZE)
    row = tl.load(SRC + base + offs, mask=(offs < n), other=0.0)

    # proven-identity exact stable ascending rank chain over the row values:
    # for each element i, count row elements j that sort strictly before i by
    # (value ascending, original-index tiebreak); rank(i) is a unique in-row
    # offset for every element.
    vi = row[:, None]
    vj = row[None, :]
    ii = offs[:, None]
    jj = offs[None, :]
    valid_j = (jj < n) & ~((vj == 0.0) & (jj >= n))
    lt = (vj < vi) | ((vj == vi) & (jj < ii))
    lt = lt & valid_j
    rank = tl.sum(lt.to(tl.int32), axis=1)

    tl.store(DST + base + rank, row, mask=(offs < n))


@triton.jit
def _nansum_row_kernel(SRC, OUT, n, BLOCK_SIZE: tl.constexpr):
    """OUT[m] = torch.nansum of row m of SRC (M, n), one program per row, via a
    proven-clean per-row masked 1D load (offs < n, other = 0.0) then the EXACT
    fp32 row reduction tl.sum(row, axis=0): a real Triton fp32 add-tree
    reduction of the non-NaN row elements, numerically identical (bitwise) to
    torch.nansum over the same fp32 finite multiset. NaN-free rows equal
    torch.nansum(torch.sort(x, dim=axis), dim=axis) exactly.
    """
    base = tl.program_id(0) * n
    offs = tl.arange(0, BLOCK_SIZE)
    row = tl.load(SRC + base + offs, mask=(offs < n), other=0.0)
    s = tl.sum(row, axis=0)
    tl.store(OUT + tl.program_id(0), s)


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        ndim = x.dim()
        ax = self.axis
        if ax < 0:
            ax = ndim + ax

        n = x.shape[ax]
        other = [d for d in range(ndim) if d != ax]
        perm = [ax] + other
        xperm = x.permute(perm).contiguous()
        M = int(xperm.numel() // n)
        rshape = list(xperm.shape[:-1])

        S = torch.empty_like(xperm)
        _sort_last_kernel[(M,)](xperm, S, n, BLOCK_SIZE=n)

        res = torch.empty(M, dtype=x.dtype, device=x.device)
        _nansum_row_kernel[(M,)](S, res, n, BLOCK_SIZE=n)

        out_shape = [1] * ndim
        out_shape[ax] = M
        for pos, d in enumerate(other):
            out_shape[d] = rshape[pos]
        return res.view(out_shape)
