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
def _argsort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Per-row ascending argsort (stable-by-index) of each row, computed in
    # Triton with per-row binary insertion sort.  The value kept in slot i
    # after the sort is exactly
    #   rank_i = #{j<i: x_j < x_i} + #{j<i: x_j == x_i}
    # which equals the torch.argsort(x, dim=-1) ordering (for distinct fp32
    # values it is the true ascending rank, and it is exactly stable on ties).
    #
    #   UB note: only O(BLOCK_SIZE) vectors are live (no BLOCK_SIZE^2 matrix),
    #   and every pointer uses uniform offsets (base + offs / base + offs + 1)
    #   -- the same form as the elementwise GE kernel -- so this stays inside
    #   the NPU local-memory budget (a full N^2 broadcast overflows it).
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N

    v = tl.load(X + base + offs, mask=mask_off, other=float("-inf"))
    perm = offs.to(tl.int32)

    i = 1
    while i < N:
        v_cur = tl.load(X + base + i)
        p_cur = i
        # elements strictly greater than the new value -> shift one slot right
        gt = (v > v_cur) & (offs < i)
        v_shift = tl.where(gt, v, 0.0)
        p_shift = tl.where(gt, perm, 0)
        # number of elements that stay to the left of the new value
        keep = tl.sum(((~gt) & (offs < i)).to(tl.int32))
        # shift the sorted prefix [0,i) right by one and write the new value
        tl.store(X + base + offs + 1, v_shift, mask=(offs < i) & (offs + 1 < N))
        tl.store(X + base + i, v_cur, mask=(i < N))
        tl.store(OUT + base + offs + 1, p_shift, mask=(offs < i) & (offs + 1 < N))
        tl.store(OUT + base + keep, p_cur, mask=(keep < N))
        # track the running permutation so slot i finally holds its own rank
        perm = tl.where(offs < i, perm - 1, perm)
        perm = tl.where(offs == keep, i, perm)
        i += 1

    tl.store(OUT + base + offs, perm.to(tl.int64), mask=mask_off)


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
