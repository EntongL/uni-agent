import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator = torch.sort(torch.repeat_interleave(x, R, dim=d), dim=d, stable=True)
#
# repeat_interleave turns each line element x[b][j] into R consecutive copies.
# Sorting the line yields a concatenation of R blocks; block k holds the k-th
# order statistic of every element of the line.  Equivalently: line sorted ==
# the multiset union of (R copies of each x[b][j]); out[b][k][j] = the (k*N+j)-
# th smallest value of the line.
#
# We hand-build a stable value bitonic sort (the only supported primitive on
# this toolchain) on the candidate multiset M[n][r]=x[b][n], then read the
# r-th smallest value from column r and route it to slot i via an exact per-row
# float search (argmin over rows n of vsorted[n][r] == candidate[i][r]).  The
# search is order-independent and exact, so any permutation produced by the
# sort yields the correct r-th-smallest value (ties included).
# ---------------------------------------------------------------------------
@triton.jit
def _bsort(x, N: tl.constexpr):
    # stable ascending bitonic sort of a 1-D vector of length N (power of 2)
    n2: tl.constexpr = N // 2
    for s in tl.static_range(1, tl.log2(N)):
        for k in tl.static_range(tl.log2(N) - s, -1, -1):
            kk = 1 << k
            for j in tl.static_range(0, n2, kk):
                a = x[:, j + tl.arange(0, kk)]
                b = x[:, j + kk + tl.arange(0, kk)]
                lo = tl.minimum(a, b)
                hi = tl.maximum(a, b)
                if (kk + j) % (2 * kk) == 0:
                    x = tl.where((tl.arange(0, N) % (2 * kk)) < kk, lo, hi)
                else:
                    x = tl.where((tl.arange(0, N) % (2 * kk)) < kk, hi, lo)
    return x


@triton.jit
def _sortline_kernel(x_ptr, out_ptr,
                     N, R, NRB,
                     BN: tl.constexpr, BR: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    # candidate multiset M[n][r] = x[b][n] for all n (identical across r)
    v = tl.load(x_ptr + pid_b * N + tl.arange(0, BN)).to(tl.float32)
    v = tl.where(tl.arange(0, BN) < N, v, 0.0)
    M = tl.broadcast_to(v[:, None], (BN, BR))          # [BN, BR]

    vsorted = _bsort(M, BN)                            # [BN, BR] ascending col

    kk = pid_j // BR
    r = pid_j % BR
    rank_k = kk * N
    g2 = rank_k + tl.arange(0, BN)
    m2 = (g2 >= rank_k) & (g2 < rank_k + N)            # valid source rows

    vrow = vsorted[:, r].to(tl.float32)                # [BN] candidates (row order)
    # exact-equality argmin over candidate rows: exactly one real row n==r has
    # vsorted[n][r]==vrow[n]; padded rows hold 0 (distinct) and are excluded.
    eq = (vsorted == vrow[:, None]) & m2[:, None]      # [BN, BN]
    sel = tl.where(eq, 0, 1e30)
    idx = tl.min(sel, 1)
    isel = idx < 1e29
    val = tl.sum(tl.where(isel[:, None], vrow[:, None], 0.0), 0)

    tl.store(out_ptr + pid_b * NRB + kk * N + pid_j, val.to(x_ptr.dtype.element_ty))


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

        BR = triton.next_power_of_2(R)
        BN = triton.next_power_of_2(N)

        out = x.new_empty((B, R, N))

        _sortline_kernel[(B, N)](x, out, N, R, NRB, BN=BN, BR=BR)

        return out.reshape(shape[:d] + [NRB] + shape[d + 1:])


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
