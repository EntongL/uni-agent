import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Elementwise mask kernel:  mask = x >= threshold   (identical to torch.ge)
# ---------------------------------------------------------------------------
@triton.jit
def _ge_mask_kernel(X, Thr, OUT, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < total
    x = tl.load(X + offs, mask=m, other=0.0)
    thr = tl.load(Thr)
    tl.store(OUT + offs, x >= thr, mask=m)


# ---------------------------------------------------------------------------
# Stable argsort of the last (flat) dim via RADIX sort, implemented with only
# portable Triton ops (tl.load/store/arange/where/cumsum + 1-D tl.sum).  No
# tl.gather / tl.topk / tl.sort / tl.histogram and no N-D reduction (those
# collapse to scalar or are unsupported on the NPU backend).
#
#   Per 1-D row of N floats (N == BN, power of two):
#     1) bit-exact float -> non-negative int32 key preserving torch order:
#          bits ^ 0x80000000   (sign flip: finite ascending, -inf < +inf)
#          |  0x00800000 iff NaN (NaN above +inf; NaN above -NaN, both stable)
#     2) radix sort on 16-bit halves (LSD) using STABLE counting sort:
#          count (1-D tl.sum, exact) -> cumstart (tl.cumsum scan) -> scatter
#        (scatter is stable for small bins, so each pass is a stable argsort)
#     3) stable scatter of indices by final key  ->  out[k] = index of k-th key
#
#   out is the permutation of torch.argsort(x, stable=True) (and of the default
#   torch.argsort, which is stable for all-distinct values).
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(X, OUT, stride_r, N, BN: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    base = r * stride_r

    i = tl.arange(0, BN)
    mi = i < N
    x = tl.load(X + base + i, mask=mi, other=0.0)
    xb = x.to(tl.int32, bitcast=True)
    isnan = (xb & 0x7FFFFF) != 0
    key = (xb ^ 0x80000000) | tl.where(isnan, 0x00800000, 0)
    key = tl.where(mi, key, 0)
    pos = i.to(tl.int32)

    for it in tl.static_range(0, 4):
        digit = (key >> (it * 16)) & 0xFFFF

        # ---- stable counting sort on `digit` ----
        cnt = tl.zeros((BK,), tl.int32)
        for b in range(0, BN, BK):
            ii = b + tl.arange(0, BK)
            cnt = tl.where(digit[:, None] == ii[None, :], cnt + 1, cnt)
        c = tl.sum(cnt, 0)
        cstart = tl.cumsum(c, 0) - c

        newkey = tl.zeros((BN,), tl.int32)
        newpos = tl.zeros((BN,), tl.int32)
        for b in range(0, BN, BK):
            ii = b + tl.arange(0, BK)
            cnt2 = tl.zeros((BK,), tl.int32)
            for b2 in range(0, BN, BK):
                jj = b2 + tl.arange(0, BK)
                cnt2 = tl.where(digit[:, None] == jj[None, :], cnt2 + 1, cnt2)
            c2 = tl.sum(cnt2, 0)
            cstart2 = tl.cumsum(c2, 0) - c2
            for b3 in range(0, BN, BK):
                kk = b3 + tl.arange(0, BK)
                mkk = kk < N
                eq = (digit[:, None] == ii[None, :]) & mkk[None, :]
                eqi = eq.to(tl.int32)
                rank_in_bin = tl.cumsum(eqi, 0) - eqi
                slot = cstart2[ii] + rank_in_bin
                newkey = tl.where(eq, key[None, :], newkey)
                newpos = tl.where(eq, pos[None, :], newpos)
        key = newkey
        pos = newpos

    # ---- final stable scatter of indices by key ----
    cnt = tl.zeros((BK,), tl.int32)
    for b in range(0, BN, BK):
        ii = b + tl.arange(0, BK)
        cnt = tl.where(key[:, None] == ii[None, :], cnt + 1, cnt)
    c = tl.sum(cnt, 0)
    cstart = tl.cumsum(c, 0) - c

    for b in range(0, BN, BK):
        ii = b + tl.arange(0, BK)
        cnt2 = tl.zeros((BK,), tl.int32)
        for b2 in range(0, BN, BK):
            jj = b2 + tl.arange(0, BK)
            cnt2 = tl.where(key[:, None] == jj[None, :], cnt2 + 1, cnt2)
        c2 = tl.sum(cnt2, 0)
        cstart2 = tl.cumsum(c2, 0) - c2
        for b3 in range(0, BN, BK):
            kk = b3 + tl.arange(0, BK)
            mkk = kk < N
            eq = (key[:, None] == ii[None, :]) & mkk[None, :]
            eqi = eq.to(tl.int32)
            rank_in_bin = tl.cumsum(eqi, 0) - eqi
            slot = cstart2[ii] + rank_in_bin
            tl.store(OUT + base + slot, pos[:, None].to(tl.int64), mask=eq)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        dev = x.device
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elem = x_flat.numel()
        thr = torch.tensor(float(self.threshold), dtype=x.dtype, device=dev)

        mask = torch.empty(n_elem, dtype=torch.bool, device=dev)
        BLOCK_EW = 1024
        _ge_mask_kernel[(triton.cdiv(n_elem, BLOCK_EW),)](x_flat, thr, mask, n_elem, BLOCK_EW)

        N = orig_shape[-1]
        rows = n_elem // N
        out = torch.empty(n_elem, dtype=torch.int64, device=dev)
        _argsort_kernel[(rows,)](x_flat, out, N, N, BN=N, BK=128, num_warps=8)

        return mask.reshape(orig_shape), out.reshape(orig_shape)
