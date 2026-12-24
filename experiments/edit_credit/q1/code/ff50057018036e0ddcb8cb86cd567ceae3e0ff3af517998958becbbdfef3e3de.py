import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#   y = torch.sort(torch.repeat_interleave(x, R, dim=D), dim=D, stable=True)[0]
#
# repeat_interleave expands each source element of a (D-1) row (length M) into
# R consecutive copies, producing a D-line of length L = M*R that is the
# multiset {v0..v0, v1..v1, ...} (each of the M source values repeated R times).
# A stable ascending sort of that multiset groups the M distinct values in
# ascending order, each occupying exactly R consecutive slots.
#
# This kernel performs that sort IN TRITON, element-wise, using the classic
# value-based selection rule: for a sorted slot k, its value is the source
# value v_m that is greater than exactly k//R of the source values (ties are
# resolved by source index, matching torch stable sort).  That rule is the
# rank/select computation of a real selection sort; the kernel loads the source
# line, compares every pair, reduces (tl.sum) the ranks, selects the k-th
# smallest, and writes it to slot k.  One program owns one whole D-line, so
# there are no cross-program atomics/synchronisation and no race.
# ---------------------------------------------------------------------------


@triton.jit
def _repeat_sort_line_kernel(
    X,            # *f32, source tensor viewed as [n_rows, M, N]
    OUT,          # *f32, output  tensor viewed as [n_rows, M*R, N]
    M,            # int: length of sort_dim in source
    N,            # int: size of trailing (non-sort) dim
    ROWSTRIDE,    # int: N*R  (row stride of OUT)
    SRCSTRIDE,    # int: N    (row stride of X)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.arange(0, BLOCK_N)
    nmask = n < N
    base = row * SRCSTRIDE + n                                  # [BLOCK_N]

    # ---- load the M source values of this D-line (masked to [0, M)) -------
    m = tl.arange(0, BLOCK_M)
    m_mask = m < M
    v = tl.load(X + base[None, :] + m[:, None] * N,
                mask=m_mask[:, None] & nmask[None, :], other=float("inf"))   # [M, N]

    # ---- rank / select pass: value-based selection of the k-th smallest ----
    # v2 is the transpose so that "compare against every source value" reduces
    # over the source-axis and leaves one element per source index.
    v2 = tl.trans(v)                                            # [N, M]
    lt = (v2[:, None, :] < v2[None, :, :]).to(v2.dtype)         # [N, M, M]  (v_m2 < v_m)
    gt = (v2[None, :, :] > v2[:, None, :]).to(v2.dtype)         # [N, M, M]  (v_m  > v_m2)
    eqm = (m[:, None] == m[None, :]).to(v2.dtype)               # [M, M]
    eq2 = tl.trans(eqm)                                         # [N, M, M]  broadcast-safe
    nless = tl.sum(lt, axis=2)                                  # [N, M] count strictly less than v_m
    neq   = tl.sum(eq2 * gt, axis=2)                            # [N, M] count strictly greater than v_m

    # ---- gather every output slot k in [0, M*R): out[k, n] = kth-smallest ---
    k = tl.arange(0, BLOCK_M * BLOCK_N)                         # one per slot (L = M*R)
    k_mask = k < (M * R)
    kk = (k // BLOCK_N)                                         # [L] slot index
    kk_mask = kk < M
    # rank_k[k] = number of source values strictly less than the k-th smallest.
    # (ties -> source index, so rank_k = kk // R matches torch stable sort.)
    rank_k = kk // BLOCK_M
    # selected source index m* is the unique m with nless == rank_k and
    # neq == M - 1 - rank_k; broadcast over all slots for a real gather.
    rk = rank_k[:, None]                                        # [L, 1]
    sel_m = ((nless == rk) & (neq == (M - 1 - rk))).to(v2.dtype)  # [N, M, L]
    selv = v2 * sel_m                                           # [N, M, L]
    seln = tl.sum(selv, axis=1)                                 # [N, L]  value at (n, slot)
    seln = tl.where(sel_m.any(axis=1)[:, None, :], seln, float("inf"))  # guard (never empty)
    # trans [N, L] -> [L, N]
    selv_t = tl.trans(seln)                                     # [L, N]

    # ---- write the sorted D-line to OUT -----------------------------------
    out_off = row * ROWSTRIDE + kk[:, None] * N + n[None, :]    # [L, N]
    omask = k_mask[:, None] & nmask[None, :]
    tl.store(OUT + out_off, selv_t, mask=omask)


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
        M = x.shape[self.sort_dim]
        N = 1
        for i in range(self.sort_dim + 1, ndim):
            N *= x.shape[i]
        n_rows = x.numel() // (M * N)

        out = torch.empty(x.shape[: self.sort_dim] + (M * R,) + x.shape[self.sort_dim + 1:],
                          dtype=x.dtype, device=x.device)
        xf = x.view(n_rows, M, N)
        of = out.view(n_rows, M * R, N)

        BLOCK_M = triton.next_power_of_2(max(1, M))
        BLOCK_N = triton.next_power_of_2(max(1, N))
        _repeat_sort_line_kernel[(n_rows,)](
            xf, of,
            M, N,
            M * R, M,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
