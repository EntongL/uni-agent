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
def _median_kernel(Y, Out, N, BLOCK: tl.constexpr, K: tl.constexpr, P: tl.constexpr):
    # k-th order statistic (0-indexed) of the N tanh values, k = K.
    # Adaptive bisection: a full-range binary search (<=K iters) plus one
    # fixed-point refinement (<=P iters).  The heavy tile loop is executed at
    # most K + P times in total, so the working set is bounded (no unbounded
    # scalar loop that forces UB growth) and small enough to fit in registers.
    k = K
    lo = tl.full([1], -1.0, dtype=tl.float32)
    hi = tl.full([1], 1.0, dtype=tl.float32)
    for _ in range(0, K):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros([1], dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m2 = offs < N
            v = tl.load(Y + offs, mask=m2, other=0.0)
            cnt += tl.sum((v <= mid).to(tl.int32))
        if cnt >= k:
            hi = mid
        else:
            lo = mid
    for _ in range(0, P):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros([1], dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m2 = offs < N
            v = tl.load(Y + offs, mask=m2, other=0.0)
            cnt += tl.sum((v <= mid).to(tl.int32))
        if cnt >= k:
            hi = mid
        else:
            lo = mid
    tl.store(Out + tl.arange(0, 1), hi)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        lo = torch.empty((), device=x.device, dtype=torch.float32)
        up = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 32768
        grid = (N // BLOCK,)
        _tanh_kernel[grid](x, y, N, BLOCK=BLOCK)
        _median_kernel[(1,)](y, lo, N, BLOCK=256, K=19, P=12)
        _median_kernel[(1,)](y, up, N, BLOCK=256, K=20, P=12)
        return (lo + up) * 0.5
