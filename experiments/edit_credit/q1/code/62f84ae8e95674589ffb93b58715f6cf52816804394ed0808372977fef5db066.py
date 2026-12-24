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
    # load working copy of the row values (mutated in-place as we sort)
    v = tl.load(x_ptr + base + offs)
    # per-position original index (companion payload carried through the sort)
    orig = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    # insertion sort: ascending by value, stable on original index.
    # scalar gather/scan is not needed; only the final store is per-element.
    for i in tl.range(1, BLOCK_SIZE):
        # key = current value at position i, key_orig = original index at position i
        key = tl.sum(tl.where(offs == i, v, tl.zeros((1,), dtype=v.dtype)))
        key_orig = tl.sum(tl.where(offs == i, offs, tl.zeros((1,), tl.int32)))
        j = i - 1
        while j >= 0:
            # cur = value currently at position j, cur_orig = its original index
            cur = tl.sum(tl.where(offs == j, v, tl.zeros((1,), dtype=v.dtype)))
            cur_orig = tl.sum(tl.where(offs == j, offs, tl.zeros((1,), tl.int32)))
            do_swap = cur > key
            if do_swap:
                # shift position j down to j+1
                v = tl.where(offs == (j + 1), cur, v)
                tl.store(out_ptr + base + (j + 1), cur_orig.to(tl.int64))
                j = j - 1
        # place key at position j+1
        v = tl.where(offs == (j + 1), key, v)
        tl.store(out_ptr + base + (j + 1), key_orig.to(tl.int64))
    # position 0 holds the final minimum; its original index is offs==0 value's source
    tl.store(out_ptr + base + 0, offs)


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
