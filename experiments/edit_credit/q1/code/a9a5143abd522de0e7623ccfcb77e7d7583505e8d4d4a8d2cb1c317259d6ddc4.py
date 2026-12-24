import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(X, Y, N, BLOCK: tl.constexpr):
    for start in range(0, N, BLOCK * tl.num_programs(0)):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.math.tanh(x)
        tl.store(Y + offs, y, mask=mask)


@triton.jit
def _lower_median_kernel(Y, Out, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    # kth order statistic with k = N//2 (lower median), 0-indexed.
    half = N // 2
    lo = tl.full([1], -1.0, dtype=tl.float32)
    hi = tl.full([1], 1.0, dtype=tl.float32)
    for _ in range(0, ITERS):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros([1], dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m2 = offs < N
            v = tl.load(Y + offs, mask=m2, other=0.0)
            cnt += tl.sum((v <= mid).to(tl.int32))
        if cnt > half:
            hi = mid
        else:
            lo = mid
    a = hi
    tl.store(Out + tl.arange(0, 1), a)


@triton.jit
def _upper_median_kernel(Y, Out, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    # kth order statistic with k = N//2 + 1 (upper median), 0-indexed.
    half = N // 2 + 1
    lo = tl.full([1], -1.0, dtype=tl.float32)
    hi = tl.full([1], 1.0, dtype=tl.float32)
    for _ in range(0, ITERS):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros([1], dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m2 = offs < N
            v = tl.load(Y + offs, mask=m2, other=0.0)
            cnt += tl.sum((v <= mid).to(tl.int32))
        if cnt > half:
            hi = mid
        else:
            lo = mid
    b = hi
    tl.store(Out + tl.arange(0, 1), b)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        lo = torch.empty((), device=x.device, dtype=torch.float32)
        up = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (256,)
        _tanh_kernel[grid](x, y, N, BLOCK=BLOCK)
        _lower_median_kernel[(1,)](y, lo, N, BLOCK=BLOCK, ITERS=24)
        _upper_median_kernel[(1,)](y, up, N, BLOCK=BLOCK, ITERS=24)
        return (lo + up) * 0.5
