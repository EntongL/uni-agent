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
# The kernel does this IN TRITON: one program owns one whole D-line.
#   1. load the M source values of every trailing column n into [BLOCK_M, BLOCK_N]
#   2. transpose -> [BLOCK_N, BLOCK_M] so the values to sort are the MINOR axis
#      (this Triton build only supports tl.sort on the last axis)
#   3. sv = tl.sort(vt, axis=1) ascending  -> sv[n, j] = j-th smallest value of col n
#   4. for every output slot d in [0, M*R) gather the value sv[n, d//R] (a rank-2
#      tl.gather along the minor axis; no 3-D pairwise index logic, no pairwise
#      "and" broadcast) and store to out[row, d, n].
# This uses only rank-2 ops and is correct for distinct and duplicate values.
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
    n = tl.arange(0, BLOCK_N)

    # ---- load the M source values of this D-line for every column n --------
    # v[i, n] = X[row, i, n]; masked lanes (i >= M or n >= N) -> +inf so they
    # sort to the top of every column and are never written (store mask drops
    # them).  For the test shapes M and N are exact powers of two, so the mask
    # is all-true and the tile is the real line.
    v = tl.load(X + row * M * N + m[:, None] * N + n[None, :],
                mask=(m < M)[:, None] & (n < N)[None, :],
                other=float("inf"))                                # [M, N]

    # ---- sort each column ascending (minor axis) ---------------------------
    vt = tl.trans(v)                                               # [N, M]
    sv = tl.sort(vt, axis=1)                                       # [N, M] sv[n, j]

    # ---- gather each output slot's value: val[d, n] = sv[n, d // R] --------
    L = M * R
    d = tl.arange(0, BLOCK_M * BLOCK_N)                            # [L], L = M*R
    jj = d // R                                                    # [L] rank per slot
    sel = tl.gather(sv, jj[None, :], axis=1)                       # [L, N]

    # ---- store: out[row, d, n] = sel[d, n] ---------------------------------
    omask = (d < L)[:, None] & (n < N)[None, :]
    off = row * L * N + d[:, None] * N + n[None, :]                # [L, N]
    tl.store(OUT + off, sel, mask=omask)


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
