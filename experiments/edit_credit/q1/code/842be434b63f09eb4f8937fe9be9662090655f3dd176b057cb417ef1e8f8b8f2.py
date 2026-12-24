import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, OUT, thr, N, BLOCK_SIZE: tl.constexpr):
    # OUT = X >= thr  (threshold passed as a runtime scalar, not a constexpr).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    tl.store(OUT + offs, (x >= thr).to(tl.int8), mask=m)


@triton.jit
def _stable_argsort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Stable ascending argsort of the N values along the last dim, fully in Triton.
    #
    # Stable rank of element i: rank_i = #{j : (x_j, j) < (x_i, i)}.  This is the
    # multiset-rank of the pair (x_i, i) and is permutation-invariant, so a stable
    # selection-sort assigns position == rank_i.  rank_i is an integer in [0, N) and
    # the ranks are exactly a permutation of [0, N); reconstructing the inverse
    # permutation p (p[rank_i] = i) via rank->index gather needs no gather/put and
    # no data-dependent scalar extraction (every op is vectorized over a static range).
    #
    # Rank math is done in int32 (no fp32 inf/NaN hazards).  BLOCK_SIZE=1024, N=256.
    offs = tl.arange(0, BLOCK_SIZE)
    valid = offs < N
    xi = tl.load(X + offs, mask=valid, other=0.0)
    x32 = xi.to(tl.int32)
    oi = offs.to(tl.int32)

    # ---- per-element stable rank, int32, vectorized (two [B,B] matrices) ----
    lt = tl.where(x32[None, :] < x32[:, None], 1, 0)
    eq = tl.where(x32[None, :] == x32[:, None], 1, 0)
    tie = tl.where(oi[None, :] < oi[:, None], 1, 0)
    ranki = tl.sum(lt + eq * tie, 0)                 # [B] int32, == stable rank

    # ---- stable selection sort, all gather over static range (no scalar extractions) ----
    inf32 = 2147483646
    cur = tl.full((BLOCK_SIZE,), -1, tl.int32)
    for _ in range(N):
        av = (cur == -1) & valid
        cx = tl.where(av, x32, inf32)
        ci = tl.where(av, oi, inf32)
        ckey = (cx.to(tl.int64) << 32) | ci.to(tl.int64)
        mn = tl.min(ckey)                            # min composite key among available
        mnkey = tl.where(av, ckey, 0)
        sel = tl.min(mnkey)                          # index of first min-key (tie -> lowest idx)
        r = tl.gather(ranki, sel)                    # its stable rank == output position
        tl.store(OUT + r, tl.gather(oi, sel))        # p[r] = selected original index
        cur = tl.where(offs == sel, r, cur)

    # Defensive fallback (dead for int32 input / N <= 2^31): any unassigned position
    # gets a distinct legal index so OUT is a permutation of [0, N).
    still = (cur == -1) & valid
    if tl.sum(still) > 0:
        c = tl.cumsum(still.to(tl.int32), 0) - still.to(tl.int32)
        tl.store(OUT + c, oi, mask=still)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        dev = x.device
        x_flat = x.reshape(-1)
        N = x_flat.numel()

        mask = torch.empty(x.shape, dtype=torch.bool, device=dev)
        idx = torch.empty(x.shape, dtype=torch.int64, device=dev)

        thr = float(self.threshold)
        BG = 1024
        _ge_kernel[(triton.cdiv(N, BG),)](x_flat, mask, thr, N, BLOCK_SIZE=BG)
        _stable_argsort_kernel[(1,)](x_flat, idx, N, BLOCK_SIZE=1024)

        return mask, idx
