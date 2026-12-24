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
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    # v[i] = current value at position i; a[i] = original index carried along.
    v = tl.load(x_ptr + base + offs)
    a = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
    for i in tl.range(BLOCK_SIZE):
        # original index of the value currently at position i
        oi = tl.sum(tl.where(offs == i, offs, tl.zeros((1,), tl.int32)))
        # k = index of the smallest remaining (value, original-index) pair
        # (stable ascending on value; ties resolved by smaller original index)
        bestv = tl.min(v)
        is_min = (v == bestv)
        is_tie = (is_min) & (a < 0)
        cmin = tl.min(tl.where(is_tie, a, tl.full((1,), 2147483647, dtype=tl.int32)))
        k = tl.min(tl.where(is_min & (a == cmin), offs, tl.full((1,), BLOCK_SIZE - 1, dtype=tl.int32)))
        # rotate the minimum to the front
        for j in tl.range(1, BLOCK_SIZE):
            nv = tl.where(offs == (j - 1), tl.sum(tl.where(offs == j, v, tl.zeros((1,), dtype=v.dtype))), v)
            na = tl.where(offs == (j - 1), tl.sum(tl.where(offs == j, a, tl.zeros((1,), tl.int32))), a)
            v = nv
            a = na
        # commit: write original index of the chosen value to output position i
        tl.store(out_ptr + base + i, oi.to(tl.int64))
        # remove the chosen value so it is not picked again
        v = tl.where(offs == k, tl.full((1,), float('inf'), dtype=v.dtype), v)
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
        xcopy = x.clone()
        order = torch.empty_like(x, dtype=torch.int64)
        _argsort_kernel[(B,)](xcopy, order, N, BLOCK_SIZE=N)
        return mask, order
