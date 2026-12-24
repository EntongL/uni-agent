import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rank_search(y_ptr, scratch_ptr, out_ptr, n, nprog, BLOCK: tl.constexpr):
    """pid 0 binary-searches the value at the median rank and stores it."""
    pid = tl.program_id(0)
    if pid != 0:
        return
    smin = tl.load(scratch_ptr + 0)
    smax = tl.load(scratch_ptr + 1)

    if (n % 2) == 1:
        rank = n // 2
        lo = smin
        hi = smax
        for _ in range(64):
            mid = (lo + hi) * 0.5
            cnt = 0
            for base in range(0, n, nprog * BLOCK):
                offs = base + tl.arange(0, BLOCK)
                m = offs < n
                yv = tl.load(y_ptr + offs, mask=m, other=0.0)
                cnt += tl.sum(tl.where(yv <= mid, 1, 0).to(tl.int32))
            if cnt > rank:
                hi = mid
            else:
                lo = mid
        tl.store(out_ptr, lo)
    else:
        lo = smin
        hi = smax
        rank = n // 2 - 1
        for _ in range(64):
            mid = (lo + hi) * 0.5
            cnt = 0
            for base in range(0, n, nprog * BLOCK):
                offs = base + tl.arange(0, BLOCK)
                m = offs < n
                yv = tl.load(y_ptr + offs, mask=m, other=0.0)
                cnt += tl.sum(tl.where(yv <= mid, 1, 0).to(tl.int32))
            if cnt > rank:
                hi = mid
            else:
                lo = mid
        v1 = lo
        lo = smin
        hi = smax
        rank = n // 2
        for _ in range(64):
            mid = (lo + hi) * 0.5
            cnt = 0
            for base in range(0, n, nprog * BLOCK):
                offs = base + tl.arange(0, BLOCK)
                m = offs < n
                yv = tl.load(y_ptr + offs, mask=m, other=0.0)
                cnt += tl.sum(tl.where(yv <= mid, 1, 0).to(tl.int32))
            if cnt > rank:
                hi = mid
            else:
                lo = mid
        v2 = lo
        tl.store(out_ptr, (v1 + v2) * 0.5)


@triton.jit
def _tanh_median_kernel(x_ptr, y_ptr, scratch_ptr, out_ptr, n,
                        nprog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)

    # Pass 1: elementwise tanh into y (persistent tiles over the whole tensor).
    for base in range(pid, n, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < n
        xv = tl.load(x_ptr + offs, mask=m)
        tl.store(y_ptr + offs, tl.math.tanh(xv), mask=m)

    # Pass 2: reduce global min (scratch[0]) and max (scratch[1]).
    smin = float("inf")
    smax = float("-inf")
    for base in range(pid, n, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < n
        yv = tl.load(y_ptr + offs, mask=m, other=0.0)
        smin = tl.minimum(smin, tl.min(tl.where(m, yv, float("inf"))))
        smax = tl.maximum(smax, tl.max(tl.where(m, yv, float("-inf"))))
    if pid == 0:
        tl.store(scratch_ptr + 0, smin)
        tl.store(scratch_ptr + 1, smax)

    # Pass 3: binary search the value at the median rank.
    _rank_search(y_ptr, scratch_ptr, out_ptr, n, nprog, BLOCK=BLOCK)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        y = torch.empty_like(x)
        scratch = torch.empty(2, dtype=x.dtype, device=x.device)
        out = torch.empty(1, dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _tanh_median_kernel[grid](x, y, scratch, out, n, 256, BLOCK=BLOCK)
        return out
