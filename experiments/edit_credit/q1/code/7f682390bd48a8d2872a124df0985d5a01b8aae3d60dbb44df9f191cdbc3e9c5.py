import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, OUT, TH, N, BLOCK_SIZE: tl.constexpr):
    # Elementwise threshold mask: out = x >= threshold  (matches torch.ge).
    # Per-row elementwise only -> UB-safe on NPU.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + base + offs, mask=mask_off, other=float("-inf"))
    res = x >= TH
    tl.store(OUT + base + offs, res, mask=mask_off)


@triton.jit
def _bstage(perm, val, idx, i, d, N, B: tl.constexpr):
    # One ascending bitonic merge stage of size 2*d over the block starting at
    # runtime offset i.  For each lane lane in [0,d): pair = (i+d+lane, i+lane).
    #   Keep order iff (value_hi < value_lo) or (tie and perm_hi < perm_lo).
    # A stable tie-break by original index makes the final order the exact
    # inverse permutation of torch.argsort (ascending, stable-by-index).
    # Only a handful of d-length vectors are live (no B^2 matrix) -> UB-safe.
    offs = tl.arange(0, B)
    lane = offs % d
    in_lo = (offs >= i) & (offs < i + d)
    lo_j = i + lane
    hi_j = i + d + lane
    v_lo = tl.load(val + lo_j, mask=in_lo, other=float("-inf"))
    v_hi = tl.load(val + hi_j, mask=in_lo, other=float("-inf"))
    p_lo = tl.load(perm + lo_j, mask=in_lo, other=0)
    p_hi = tl.load(perm + hi_j, mask=in_lo, other=0)
    # True => this lane's two values are OUT of ascending order -> swap.
    swap = (v_lo > v_hi) | ((v_lo == v_hi) & (p_lo > p_hi))
    tl.store(perm + lo_j, tl.where(swap, p_hi, p_lo), mask=in_lo)
    tl.store(perm + hi_j, tl.where(swap, p_lo, p_hi), mask=in_lo)


@triton.jit
def _argsort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Stable ascending argsort of each row = exact inverse permutation of
    # torch.argsort(x, dim=-1) (== torch.argsort for fp32):  out[rank_i] = i.
    #
    #   Build perm[k] = k and val[k] = x[k]; bitonic-sort perm in-place by
    #   (value, original index).  The whole sort is per-row; only O(N) local
    #   UB is live per stage (one perm register + O(N) scratch), so this avoids
    #   the BLOCK_SIZE^2 UB overflow of a rank-matrix formulation.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    perm = tl.full((BLOCK_SIZE,), 0, tl.int32)
    perm = tl.where(mask, offs, perm)             # perm[k] = k
    val = tl.load(X + base + offs, mask=mask, other=float("-inf"))

    # ---- phase 1: build ascending bitonic sequences ----
    k = 2
    while k <= BLOCK_SIZE:
        h = k // 2
        i = 0
        while i < BLOCK_SIZE:
            _bstage(perm, val, offs, i, h, N, BLOCK_SIZE)
            i += k
        k *= 2

    # ---- phase 2: merge into one ascending sequence ----
    k = BLOCK_SIZE
    while k > 1:
        h = k // 2
        i = 0
        while i < BLOCK_SIZE:
            _bstage(perm, val, offs, i, h, N, BLOCK_SIZE)
            i += k
        k = h

    tl.store(OUT + base + offs, perm.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        if x.dim() == 1:
            N = x.numel()
            x2d = x.reshape(1, N)
        else:
            N = x.shape[-1]
            x2d = x.reshape(-1, N)
        R = x2d.shape[0]
        BS = triton.next_power_of_2(N)
        out_shape = list(x.shape)

        mask = torch.empty(out_shape, device=dev, dtype=torch.bool)
        mask2d = mask.view(R, N)
        _ge_kernel[(R,)](x2d, mask2d, self.threshold, N, BLOCK_SIZE=BS)

        idx = torch.empty(out_shape, device=dev, dtype=torch.int64)
        idx2d = idx.view(R, N)
        _argsort_kernel[(R,)](x2d, idx2d, N, BLOCK_SIZE=BS)

        return mask, idx
