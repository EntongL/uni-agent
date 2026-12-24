import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, OUT, thr, N, BLOCK_SIZE: tl.constexpr):
    # Elementwise: OUT = X >= thr  (threshold passed as a runtime scalar, not a constexpr).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    r = (x >= thr).to(tl.int8)
    tl.store(OUT + offs, r, mask=mask)


@triton.jit
def _stable_argsort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Stable ascending argsort of the N values along the last dimension, fully in
    # Triton (no torch data-dependent control flow).
    #
    # For a permutation p of {0..N-1}, rank(p[i]) = #{j : (x_j, j) < (x_i, i)}
    # under the stable ascending order (value, then original index).  That rank is
    # the exact multiset-rank of the pair (x_i, i) and does not depend on p, so a
    # stable selection-sort (smallest unassigned element each step) yields
    # position = rank.  Reconstructing p from ranks therefore does not require a
    # global gather / index_put, only a rank->index scan.
    offs = tl.arange(0, BLOCK_SIZE)
    valid = offs < N
    x = tl.load(X + offs, mask=valid, other=float("inf"))
    xi = offs.to(tl.float32)

    # Precompute per-element stable rank (all fp32, exactly representable for N<=2^24).
    less = tl.where(x[None, :] < x[:, None], 1.0, 0.0)          # x_j < x_i
    leq = tl.where(x[None, :] == x[:, None], 1.0, 0.0)          # x_j == x_i
    tie = tl.where(xi[None, :] < xi[:, None], 1.0, 0.0)         # j < i  (strict)
    less_or_eq_before = less + (leq * tie)                       # (x_j,x_jidx) < (x_i,x_ii)
    rank = tl.sum(less_or_eq_before, 0)                          # [BLOCK_SIZE]
    ranki = rank.to(tl.int32)
    x_i32 = x.to(tl.int32)
    pos = tl.full((BLOCK_SIZE,), -1, tl.int32)

    for _ in range(N):
        # Mask out already-assigned elements; remaining ones compare by (value, index).
        avail = (pos == -1) & valid
        xeff = tl.where(avail, x, float("inf"))
        ieff = tl.where(avail, xi, float("inf"))
        mval = tl.min(xeff)
        mval_i32 = mval.to(tl.int32)
        # Exact value match among available elements, then smallest original index.
        ismin = avail & (x_i32 == mval_i32)
        minidx = tl.min(tl.where(ismin, ieff, float("inf")))
        sel = avail & (x_i32 == mval_i32) & (xi == minidx)
        # Unique: assign its stable rank as the output position.
        selr = tl.sum(tl.where(sel, ranki, 0))
        seli = tl.sum(tl.where(sel, offs, 0))
        pos = tl.where(sel, ranki, pos)
        tl.store(OUT + selr, seli)

    # Defensive fallback (dead for fp32 input / N <= 2^24): any position left
    # unassigned gets a legal distinct index so OUT is a permutation of [0, N).
    still = (pos == -1) & valid
    if tl.sum(still) > 0:
        cnt = tl.cumsum(still.to(tl.int32), 0) - still.to(tl.int32)
        pos = tl.where(still, cnt, pos)
        tl.store(OUT + pos, offs, mask=still)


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
