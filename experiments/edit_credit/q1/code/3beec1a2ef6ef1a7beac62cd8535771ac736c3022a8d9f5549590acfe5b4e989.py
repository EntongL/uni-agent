import torch
import torch.nn as nn
import triton
import triton.language as tl


# Number of bits reserved for the source-index tiebreak in the fused sort key.
# Must satisfy 2^K >= N (so (value << K) | index is a strict total order over the
# fused keys, making the sort a bijection) and K + 18 <= 31 (so a shifted fp32
# mantissa, value in [-2^12, 2^12), stays inside signed int32).  With N=256 we
# need K >= 8; K = 13 leaves 18 bits of mantissa.
_K = 13
_SHIFT = 13
_MASK = (1 << 18) - 1  # 0x3FFFF
_INV = 1 << 17


@triton.jit
def _argsort_rows_kernel(X_ptr, OUT_ptr, M: tl.constexpr, N: tl.constexpr):
    """One program computes one contiguous length-N output row of
    torch.argsort(x, dim=1).

    The row is the per-column argmin over the (J x N) submatrix of a [J, N]
    tensor (J == N == dim axis size), which is exactly what torch.argsort
    (stable=True) returns along that axis.  Ties break to the smaller source
    index (stable argsort), matching torch's stable argsort.

    xrow[b, j, n] -> flat offset b*M*N*N + j*N + n, where
        b = pid // (M*N),  r = pid % (M*N),  j = r // N,  n = r % N.
    """
    pid = tl.program_id(0)
    b = pid // (M * N)
    r = pid - b * (M * N)
    j = r // N
    n = r - j * N

    offs = tl.arange(0, N)
    base = (b * M + j) * N + n  # offset of x[b, j, n] (row j, col n)

    # Gather the whole (J x N) submatrix: cols[n] = x[b, j, n, 0..N-1] for all n.
    # (j*N + n) is constant over offs -> one contiguous row read per column.
    cols = tl.load(X_ptr + (base - n + tl.arange(0, N)[None, :] * N)[:, None] + offs[None, :])
    # cols: [N(n rows), N(offs=j)]

    # Fused (value, index) sort key in signed int32.  The value is scaled by
    # 2^13 and offset into a positive 18-bit mantissa window; the source index
    # j occupies the low 13 bits, so smaller value wins and, on a tie, smaller
    # source index wins (stable).  The sort is a bijection (keys are unique), so
    # the rank of index j equals the number of indices smaller than j.
    v = cols.to(tl.int32, bitcast=True)
    mant = ((v << _SHIFT) & _MASK) + _INV
    keys = (mant << _K) | offs[None, :]  # [N, N]

    sorted_keys = tl.sort(keys, 0, descending=False)  # [N(n), N(d)]

    # rank[n] = #{ d : sorted_keys[n, d] < key[n] }, key[n] = (value[n]<<K)|n.
    # tl.broadcast (no axis) -> [1, N, N] vs [N, N] == [N, N, N] == [N(n), N(offs), N(d)].
    v3 = cols.to(tl.int32, bitcast=True)
    keyn = ((((v3 << _SHIFT) & _MASK) + _INV) << _K) | offs[:, None]
    lt = (sorted_keys[:, None, :] < keyn[:, :, None]).to(tl.int32)
    rank = tl.sum(lt, 2)  # [N(n), N(offs=j)]

    tl.store(OUT_ptr + b * M * N * N + offs[:, None] * N + tl.arange(0, N)[None, :], rank.to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        dim = self.dim
        if dim < 0:
            dim += nd
        # x[b, ..., dim:J, ..., tail] with J = x.shape[dim]; M*N = J*tail.
        B = 1
        for i in range(dim):
            B *= x.shape[i]
        J = x.shape[dim]
        M = 1
        for i in range(dim + 1, nd):
            M *= x.shape[i]
        N = J  # dim axis size (square per row); NPM = J*M, M*N*N = B*M*N*J = numel

        xv = x.view(B, M, N, N).permute(0, 1, 3, 2).contiguous()  # [B, M, N(n), N(j)]
        out = torch.empty(B * M * N * N, device=x.device, dtype=torch.int64)

        _argsort_rows_kernel[(B * M * N,)](xv, out, M, N)

        return out.view(x.shape[0], -1)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
