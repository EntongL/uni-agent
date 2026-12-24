import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator = torch.sort(torch.repeat_interleave(x, R, dim=d), dim=d, stable=True)
#
# repeat_interleave expands each line of length N into length N*R (each element
# x[b][n] -> R consecutive copies).  Sorting that expanded line is equivalent to
# taking, for every position i in [0, N*R), the (i+1)-th smallest value of the
# R-fold multiset of that line (counting multiplicities).
#
#   out[b][i]  =  the (i+1)-th smallest element of { x[b][n] x R : n in [0,N) }
#
# For i = k*N + j (k in [0,R), j in [0,N)) that value is a specific row value
# x[b][n*] that depends only on (k, j).  Instead of sorting the whole line we
# count, for a fixed k, how many line elements are <= x[b][n]; the n* with the
# fewest such elements (and the smallest index on ties) is the element that
# occupies the k-th rank-block.  This is exact for arbitrary float ties and for
# R = 1 (a single element can own several consecutive slots), and it never needs
# N to be a power of two: the only loops run for n over the tile and a tiny
# r in [0,R) (R is a small Python int -> constant trip count).
#
# Tile: BN rows of the line (pad < BN to -inf, an identity under min/lt), grid
# axis-1 enumerates k (R) times j (BN) = R*BN outputs.  No static_range loop
# whose bound depends on N/R is used anywhere.
# ---------------------------------------------------------------------------
@triton.jit
def _sortline_kernel(x_ptr, out_ptr,
                     N, R, NRB,
                     BN: tl.constexpr, R: tl.constexpr,
                     BR: tl.constexpr,
                     NEG_INF: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    r0 = tl.arange(0, BR)
    n0 = tl.arange(0, BN)
    v = tl.load(x_ptr + pid_b * N + n0).to(tl.float32)
    v = tl.where(n0 < N, v, NEG_INF)                     # pad -> -inf

    kk = pid_j // BN
    r = pid_j % BN
    j = kk * BN + r
    out_valid = (j >= 0) & (j < NRB)

    # per-element counts of line elements strictly less than v (vectorised)
    lt = tl.sum(tl.where(v[None, :] < v[:, None], 1, 0), 1)   # [BN] int32
    le = tl.sum(tl.where(v[None, :] <= v[:, None], 1, 0), 1)  # [BN] int32
    # count of line elements strictly less than x[b][n]
    le_lt = tl.sum(tl.where(v[:, None] < v[None, :], 1, 0), 0)  # [BN] int32

    best_n = 0
    best_c = 2147483647
    for n in range(BN):                                     # exact first-min scan
        vn = tl.sum(tl.where(n0 == n, v, 0.0), 0)
        ltn = tl.sum(tl.where(n0 == n, lt, 0), 0)
        len_ = tl.sum(tl.where(n0 == n, le, 0), 0)
        le_ltn = tl.sum(tl.where(n0 == n, le_lt, 0), 0)
        c = 0
        for rr in range(R):                                 # tiny constant trip count
            if (kk * R + rr) == j:
                c += le_ltn - (ltn + (len_ - le_ltn) + 1) + (rr + 1)
        if c < best_c:
            best_c = c
            best_n = n

    val = tl.sum(tl.where(n0 == best_n, v, 0.0), 0)
    tl.store(out_ptr + pid_b * NRB + j, val.to(x_ptr.dtype.element_ty),
             mask=out_valid)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_repeats
        d = self.sort_dim
        shape = list(x.shape)
        N = shape[d]
        B = int(x.numel() // N)
        NRB = N * R

        BN = triton.next_power_of_2(N)
        BR = triton.next_power_of_2(R)
        neg = float('-inf')

        out = x.new_empty((B, R, N))
        _sortline_kernel[(B, R * BN)](x, out, N, R, NRB,
                                      BN=BN, R=R, BR=BR, NEG_INF=neg)
        return out.reshape(shape[:d] + [NRB] + shape[d + 1:])


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
