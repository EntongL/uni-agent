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
def _median_kernel(Y, Out, N, BLOCK: tl.constexpr):
    # global median of N values (N even -> average of two middle)
    # use selection: count how many elements < candidate
    # We do a simple approach: load all into registers is too big.
    # Use iterative binary search on value range via histogram-free counting.
    # Simpler: since N is fixed and moderate (128*3*32*32=393216),
    # do a multi-pass counting sort style selection.
    # Find min and max first.
    lo = tl.full([1], float('inf'), dtype=tl.float32)
    hi = tl.full([1], float('-inf'), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(Y + offs, mask=mask, other=0.0)
        lo = tl.minimum(lo, tl.min(v))
        hi = tl.maximum(hi, tl.max(v))
    # We need the two middle order statistics. N even: indices N/2-1 and N/2 (0-based)
    # Use value binary search: find smallest value v such that count(< v) >= k
    # For even N, median = (a + b)/2 where a = element at rank N/2-1, b = rank N/2
    # Compute a: smallest v with count(<= v) >= N/2
    # Compute b: smallest v with count(<= v) >= N/2 + 1
    half = N // 2
    # binary search on value
    lo_val = lo
    hi_val = hi
    for _ in range(0, 64):
        mid = (lo_val + hi_val) * 0.5
        # count elements <= mid
        cnt = tl.zeros([1], dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Y + offs, mask=mask, other=0.0)
            cnt += tl.sum((v <= mid).to(tl.int32))
        if cnt >= half:
            hi_val = mid
        else:
            lo_val = mid
    a = hi_val
    # for b, count <= mid >= half+1
    lo_val = lo
    hi_val = hi
    for _ in range(0, 64):
        mid = (lo_val + hi_val) * 0.5
        cnt = tl.zeros([1], dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Y + offs, mask=mask, other=0.0)
            cnt += tl.sum((v <= mid).to(tl.int32))
        if cnt >= half + 1:
            hi_val = mid
        else:
            lo_val = mid
    b = hi_val
    result = (a + b) * 0.5
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _tanh_kernel[grid](x, y, N, BLOCK=BLOCK)
        _median_kernel[(1,)](y, out, N, BLOCK=BLOCK)
        return out
