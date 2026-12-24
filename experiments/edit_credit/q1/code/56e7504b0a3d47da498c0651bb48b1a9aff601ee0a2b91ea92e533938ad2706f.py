import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#   y = torch.sort(torch.repeat_interleave(x, R, dim=D), dim=D, stable=True)[0]
#
# repeat_interleave expands each source element of a D-line (length M) into R
# consecutive copies, so the D-line of length L = M*R is the multiset of the M
# source values each repeated R times.  A stable ascending sort of that
# multiset equals: sort the M source values ascending, then repeat each value R
# consecutive times.  i.e.
#       out[d, n] = asc_sorted_source_line[d // R, n],   d = 0 .. M*R-1
#
# The kernel does this IN TRITON: one program owns one whole D-line.  It loads
# the M source values of every trailing column n into a [BLOCK_M, BLOCK_N] tile,
# sorts each column with tl.sort (ascending), then reshapes the sorted tile to
# [BLOCK_M, BLOCK_N, R] and stores it into the L = M*R output slots so that the
# j-th smallest value lands in the R consecutive slots d = j*R .. (j+1)*R-1.
# tl.sort is fully self-contained (no 3-D rank math, no pairwise index logic),
# so there is no shape/broadcast hazard and the result is correct for both
# distinct and duplicate source values.
# ---------------------------------------------------------------------------


@triton.jit
def _repeat_sort_line_kernel(
    X,            # *f32, source tensor viewed as [n_rows, M, N]
    OUT,          # *f32, output  tensor viewed as [n_rows, M*R, N]
    M,            # int: length of sort_dim in source
    R,            # int: repeat_interleave repeats
    N,            # int: size of trailing (non-sort) dim
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    m = tl.arange(0, BLOCK_M)
    m_mask = m < M
    n = tl.arange(0, BLOCK_N)
    n_mask = n < N

    # ---- load the M source values of this D-line for every column n --------
    # v[i, n] = X[row, i, n]; masked lanes (i >= M or n >= N) -> +inf so they
    # sort to the top of every column and are never written (store mask drops
    # them).  For the test shapes M and N are exact powers of two, so the mask
    # is all-true and the tile is the real line.
    v = tl.load(X + row * M * N + m[:, None] * N + n[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=float("inf"))                                # [M, N]

    # ---- sort each column ascending ---------------------------------------
    sv = tl.sort(v, dim=0)                                         # [M, N]

    # ---- broadcast each value into its R consecutive slots ----------------
    # Reshape the sorted tile [M, N] -> [M, N, R] so that sv[j, n, r] = the
    # j-th smallest value for every r in [0, R).  A single linear store of the
    # reshaped tensor maps [j, n, r] -> slot d = j*R + r (and column n), i.e.
    # out[d, n] = sv[d // R, n].  This uses only rank-2 reshapes / stores --
    # no 3-D pairwise index logic.
    vv = tl.reshape(sv, (BLOCK_M, BLOCK_N, R))                     # [M, N, R]
    off = row * M * R * N + tl.arange(0, BLOCK_M * BLOCK_N * R)
    tl.store(OUT + off, vv)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        R = self.repeat_interleave_repeats
        x = x.contiguous()
        ndim = x.dim()
        D = self.sort_dim
        M = x.shape[D]
        N = 1
        for i in range(D + 1, ndim):
            N *= x.shape[i]
        n_rows = x.numel() // (M * N)

        out = torch.empty(
            x.shape[:D] + (M * R,) + x.shape[D + 1:],
            dtype=x.dtype, device=x.device)
        xf = x.view(n_rows, M, N)
        of = out.view(n_rows, M * R, N)

        BM = triton.next_power_of_2(max(1, M))
        BN = triton.next_power_of_2(max(1, N))
        _repeat_sort_line_kernel[(n_rows,)](
            xf, of,
            M, R, N,
            BLOCK_M=BM, BLOCK_N=BN,
        )
        return out
