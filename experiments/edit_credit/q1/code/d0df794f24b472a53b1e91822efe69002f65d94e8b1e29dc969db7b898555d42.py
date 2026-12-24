import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(x_ptr, thr_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    thr = tl.load(thr_ptr)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row * N + offs)
    m = x >= thr
    tl.store(out_ptr + row * N + offs, m)


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Per-program (one row per program) ascending argsort via selection sort.
    # x holds the row values (loaded at its own offset), a[i] the original index
    # of the value at position i (seeded to the identity).  Each step removes the
    # current minimum (value, then original index, strict total order) and shifts
    # positions [k+1..] left by one; the removed element's original index is the
    # ascending argsort position.  All gather/store ops are scalar-indexed.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + base + offs)
    a = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for i in tl.range(BLOCK_SIZE):
        oi = tl.sum(tl.where(offs == i, offs, tl.zeros((1,), tl.int32)))
        a = tl.where(offs == i, oi, a)
        bestv = tl.min(x)
        is_min = (x == bestv)
        is_tie = is_min & (a < 0)
        cmin = tl.min(tl.where(is_tie, a, tl.full((1,), 2147483647, dtype=tl.int32)))
        k = tl.min(tl.where(is_min & (a == cmin), offs, tl.full((1,), BLOCK_SIZE - 1, dtype=tl.int32)))
        for j in tl.range(1, BLOCK_SIZE):
            nv = tl.where(offs == (j - 1), tl.sum(tl.where(offs == j, x, tl.zeros((1,), dtype=x.dtype))), x)
            na = tl.where(offs == (j - 1), tl.sum(tl.where(offs == j, a, tl.zeros((1,), tl.int32))), a)
            x = nv
            a = na
        tl.store(out_ptr + base + i, oi.to(tl.int64))
        x = tl.where(offs == k, tl.full((1,), float('inf'), dtype=x.dtype), x)
        a = tl.where(offs == k, 0, a)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        mask = torch.empty_like(x, dtype=torch.bool)
        thr = torch.tensor(float(self.threshold), device=x.device, dtype=x.dtype)
        _ge_kernel[(B,)](x, thr, mask, N, BLOCK_SIZE=N)
        order = torch.empty_like(x, dtype=torch.int64)
        _argsort_kernel[(B,)](x, order, N, BLOCK_SIZE=N)
        return mask, order
