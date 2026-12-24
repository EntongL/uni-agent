import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _count_le_kernel(Y, CNT, N, threshold, BLOCK: tl.constexpr):
    # Count number of elements <= threshold, store result in CNT
    pid = tl.program_id(0)
    total = tl.zeros((1,), dtype=tl.int32)
    for start in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(Y + offs, mask=mask, other=0.0)
        total += tl.sum(tl.where(v <= threshold, 1, 0).to(tl.int32), axis=0)
    tl.atomic_add(CNT, total[0])


@triton.jit
def _median_binary_search(Y, OUT, N, BLOCK: tl.constexpr, GRID: tl.constexpr):
    # Binary search for median in [-1, 1]
    # N elements, median is average of k_low and k_high order statistics
    n = N
    k_low = (n - 1) // 2
    k_high = n // 2

    # Find k_low-th smallest (0-indexed): smallest v such that count(<=v) >= k_low+1
    lo = -1.0
    hi = 1.0
    for _ in range(30):
        mid = (lo + hi) * 0.5
        # count elements <= mid using a separate kernel would be ideal
        # but we're in a single kernel, so count inline
        cnt = tl.zeros((1,), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Y + offs, mask=mask, other=0.0)
            cnt += tl.sum(tl.where(v <= mid, 1, 0).to(tl.int32), axis=0)
        if cnt[0] >= (k_low + 1):
            hi = mid
        else:
            lo = mid
    val_low = hi

    lo = -1.0
    hi = 1.0
    for _ in range(30):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros((1,), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Y + offs, mask=mask, other=0.0)
            cnt += tl.sum(tl.where(v <= mid, 1, 0).to(tl.int32), axis=0)
        if cnt[0] >= (k_high + 1):
            hi = mid
        else:
            lo = mid
    val_high = hi

    result = (val_low + val_high) * 0.5
    tl.store(OUT, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)
        BLOCK = 4096
        grid = ((n + BLOCK - 1) // BLOCK,)
        _tanh_kernel[grid](x, y, n, BLOCK=BLOCK, num_warps=8)

        out = torch.empty((), device=x.device, dtype=x.dtype)
        _median_binary_search[(1,)](y, out, n, BLOCK=4096, GRID=1, num_warps=8)
        return out
