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
def _bitonic_sort_stable_asc(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Stable ascending argsort of one row = the exact inverse permutation of
    # torch.argsort(x, dim=-1), which equals torch.argsort(stable=True) for
    # fp32.  We bitonic-sort the identity permutation in-place, keyed by value
    # and (on ties) by original index, all on in-register vectors via
    # tl.where (no pointer arithmetic on runtime offsets).
    #
    #   out[rank_i] = i  and  rank_i = #{j: x_j < x_i} + #{j<i: x_j == x_i}
    #   so the stored value at position i is the original index i, i.e. the
    #   standard ascending, stable-by-index argsort.  Local UB is only a few
    #   BLOCK_SIZE-length vectors (no BLOCK_SIZE^2 matrix) -> NPU-safe.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    rev = BLOCK_SIZE - 1 - offs
    valid = offs < N

    v = tl.load(X + base + offs, mask=valid, other=float("-inf"))
    # Key vector ascending by (value, original index); stable => equal values
    # keep index order (ties are resolved by the original index ascending).
    key = v.to(tl.float64) + (offs.to(tl.float64) + 1.0) * 1e-30
    p = offs
    valid_b = valid

    # ---- build ascending bitonic sequences (phase 1) ----
    k = 2
    while k <= BLOCK_SIZE:
        h = k // 2
        for blk in tl.static_range(BLOCK_SIZE // k):
            b0 = blk * k
            inb = offs >= b0
            inb2 = inb & (offs < b0 + k)
            half0 = inb2 & (offs >= b0 + h)      # upper half of the block
            j = offs - b0
            hi = j >= h
            v0 = tl.where(hi, v, float("inf"))   # v at block index (j+h)
            v1 = tl.where(hi, float("inf"), v)   # v at block index (j)
            p0 = tl.where(hi, p, 0)
            p1 = tl.where(hi, 0, p)
            key0 = tl.where(hi, key, float("inf"))
            key1 = tl.where(hi, float("inf"), key)
            sel0 = (v0 < v1) | ((v0 == v1) & (p0 < p1))
            sel1 = (v1 < v0) | ((v1 == v0) & (p1 < p0))
            v = tl.where(inb2, tl.where(hi, tl.where(sel0, v1, v0), tl.where(sel1, v0, v1)), v)
            p = tl.where(inb2, tl.where(hi, tl.where(sel0, p1, p0), tl.where(sel1, p0, p1)), p)
            key = tl.where(inb2, tl.where(hi, tl.where(sel0, key1, key0), tl.where(sel1, key0, key1)), key)
        k *= 2

    # ---- merge into one ascending sequence (phase 2) ----
    k = BLOCK_SIZE
    while k > 1:
        h = k // 2
        for blk in tl.static_range(BLOCK_SIZE // k):
            b0 = blk * k
            inb = offs >= b0
            inb2 = inb & (offs < b0 + k)
            half0 = inb2 & (offs >= b0 + h)
            j = offs - b0
            hi = j >= h
            v0 = tl.where(hi, v, float("inf"))
            v1 = tl.where(hi, float("inf"), v)
            p0 = tl.where(hi, p, 0)
            p1 = tl.where(hi, 0, p)
            key0 = tl.where(hi, key, float("inf"))
            key1 = tl.where(hi, float("inf"), key)
            sel0 = (v0 < v1) | ((v0 == v1) & (p0 < p1))
            sel1 = (v1 < v0) | ((v1 == v0) & (p1 < p0))
            v = tl.where(inb2, tl.where(hi, tl.where(sel0, v1, v0), tl.where(sel1, v0, v1)), v)
            p = tl.where(inb2, tl.where(hi, tl.where(sel0, p1, p0), tl.where(sel1, p0, p1)), p)
            key = tl.where(inb2, tl.where(hi, tl.where(sel0, key1, key0), tl.where(sel1, key0, key1)), key)
        k = h

    tl.store(OUT + base + offs, p.to(tl.int64), mask=valid_b)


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
        _bitonic_sort_stable_asc[(R,)](x2d, idx2d, N, BLOCK_SIZE=BS)

        return mask, idx
