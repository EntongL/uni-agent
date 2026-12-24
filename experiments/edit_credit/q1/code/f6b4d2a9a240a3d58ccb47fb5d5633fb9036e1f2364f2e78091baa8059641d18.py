import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator = torch.sort(torch.repeat_interleave(x, R, dim=d), dim=d, stable=True)
#
# repeat_interleave turns each line element x[b][j] into R consecutive copies.
# Sorting the line yields a concatenation of R blocks; block k holds the k-th
# order statistic of every element of the line, i.e. out[b][k][j] is the
# (k*N + j)-th smallest value of the line (a stable order statistic).
#
# We hand-build a value-only bitonic sort on the candidate multiset
# M[n][r] = x[b][n] (identical across r), then read the r-th smallest value from
# column r and route it to slot i through an exact per-row float search
# (argmin over rows n of vsorted[n][r] == candidate[i][r]).  The search is
# order-independent and exact, so any permutation the sort emits still yields
# the correct r-th-smallest value (ties included).
# ---------------------------------------------------------------------------
@triton.jit
def _bsort(x, L: tl.constexpr, N: tl.constexpr, N2: tl.constexpr):
    # stable ascending bitonic sort of a 1-D vector of length N = 2**L (>= 4)
    for s in tl.static_range(1, L):
        for k in tl.static_range(L - s, -1, -1):
            kk = 1 << k
            for j in tl.static_range(0, N2, kk):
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
                     L: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr,
                     N2: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    v = tl.load(x_ptr + pid_b * N + tl.arange(0, BN)).to(tl.float32)
    v = tl.where(tl.arange(0, BN) < N, v, 0.0)
    M = tl.broadcast_to(v[:, None], (BN, BR))          # [BN, BR]
    vsorted = _bsort(M, L, BN, N2)                     # [BN, BR] ascending col

    kk = pid_j // BR
    r = pid_j % BR
    rank_k = kk * N
    g2 = rank_k + tl.arange(0, BN)
    m2 = (g2 >= rank_k) & (g2 < rank_k + N)            # valid source rows

    vrow = vsorted[:, r].to(tl.float32)                # [BN] candidates (row order)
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
        L = BN.bit_length() - 1
        N2 = BN // 2

        out = x.new_empty((B, R, N))

        _sortline_kernel[(B, N)](x, out, N, R, NRB, L=L, BN=BN, BR=BR, N2=N2)

        return out.reshape(shape[:d] + [NRB] + shape[d + 1:])


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
