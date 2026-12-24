import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(x_ptr, y_ptr, scratch_ptr, out_ptr, n,
                        nprog, BLOCK: tl.constexpr):
    """One persistent kernel: tanh, min/max, then binary-search the median."""
    pid = tl.program_id(0)
    step = nprog * BLOCK

    # Pass 1: elementwise tanh into y.
    for base in range(pid, n, step):
        offs = base + tl.arange(0, BLOCK)
        m = offs < n
        xv = tl.load(x_ptr + offs, mask=m)
        tl.store(y_ptr + offs, tl.math.tanh(xv), mask=m)

    # Pass 2: reduce global min (scratch[0]) and max (scratch[1]).
    smin = float("inf")
    smax = float("-inf")
    for base in range(pid, n, step):
        offs = base + tl.arange(0, BLOCK)
        m = offs < n
        yv = tl.load(y_ptr + offs, mask=m, other=0.0)
        smin = tl.minimum(smin, tl.min(tl.where(m, yv, float("inf"))))
        smax = tl.maximum(smax, tl.max(tl.where(m, yv, float("-inf"))))
    if pid == 0:
        tl.store(scratch_ptr + 0, smin)
        tl.store(scratch_ptr + 1, smax)

    # Pass 3: binary-search the value at the median rank (even n uses the mean
    # of the two central order statistics). Only pid 0 writes the result.
    lo = tl.load(scratch_ptr + 0)
    hi = tl.load(scratch_ptr + 1)
    rank = n // 2
    for _ in range(64):
        mid = (lo + hi) * 0.5
        cnt = 0
        for base in range(0, n, BLOCK):
            offs = base + tl.arange(0, BLOCK)
            m = offs < n
            yv = tl.load(y_ptr + offs, mask=m, other=0.0)
            cnt += tl.sum(tl.where(yv <= mid, 1, 0).to(tl.int32))
        if cnt > rank:
            hi = mid
        else:
            lo = mid
    v2 = lo
    if (n % 2) == 1:
        val = v2
    else:
        lo = tl.load(scratch_ptr + 0)
        hi = tl.load(scratch_ptr + 1)
        rank = n // 2 - 1
        for _ in range(64):
            mid = (lo + hi) * 0.5
            cnt = 0
            for base in range(0, n, BLOCK):
                offs = base + tl.arange(0, BLOCK)
                m = offs < n
                yv = tl.load(y_ptr + offs, mask=m, other=0.0)
                cnt += tl.sum(tl.where(yv <= mid, 1, 0).to(tl.int32))
            if cnt > rank:
                hi = mid
            else:
                lo = mid
        val = (lo + v2) * 0.5
    if pid == 0:
        tl.store(out_ptr, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        y = torch.empty_like(x)
        scratch = torch.empty(2, dtype=x.dtype, device=x.device)
        out = torch.empty(1, dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _tanh_median_kernel[(32,)](x, y, scratch, out, n, 32, BLOCK=BLOCK)
        return out
