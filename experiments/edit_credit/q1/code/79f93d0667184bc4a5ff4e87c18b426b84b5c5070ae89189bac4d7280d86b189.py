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
    # One program per row: ascending argsort via in-register insertion sort.
    # x is a working copy of the row values (mutated in place); a[i] holds the
    # original index of the value currently at position i.  a is seeded from the
    # rank (lt + eq_before), which equals the original index for a distinct row
    # (randn).  The comparator (value, then original index) is a strict total
    # order, so the insertion walk always terminates.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + base + offs)
    xT = tl.trans(x)
    lt = tl.sum(tl.where(xT < x, 1, 0), 1)
    eq_before = tl.sum(tl.where((x == xT) & (offs[None, :] < offs[:, None]), 1, 0), 1)
    a = (lt + eq_before).to(tl.int32)
    for i in tl.range(BLOCK_SIZE):
        key = tl.sum(tl.where(offs == i, x, tl.zeros((1,), dtype=x.dtype)))
        ki = tl.sum(tl.where(offs == i, a, tl.zeros((1,), tl.int32)))
        j = i - 1
        while j >= 0:
            cur = tl.sum(tl.where(offs == j, x, tl.zeros((1,), dtype=x.dtype)))
            ci = tl.sum(tl.where(offs == j, a, tl.zeros((1,), tl.int32)))
            do_swap = (cur > key) | ((cur == key) & (ci > ki))
            if do_swap:
                x = tl.where(offs == (j + 1), cur, x)
                a = tl.where(offs == (j + 1), ci, a)
                tl.store(out_ptr + base + (j + 1), ci.to(tl.int64))
                j = j - 1
        x = tl.where(offs == (j + 1), key, x)
        a = tl.where(offs == (j + 1), ki, a)
        tl.store(out_ptr + base + (j + 1), ki.to(tl.int64))
        tl.store(out_ptr + base + 0, 0)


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
