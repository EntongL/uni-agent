import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _median_kernel(Out, Result, N, BLOCK: tl.constexpr):
    # tanh output is in [-1, 1]; binary search the value such that
    # exactly target elements are <= it. Median of even N = avg of two middles.
    lo = -1.0
    hi = 1.0
    half = N // 2
    for _ in range(40):
        mid = (lo + hi) / 2
        count_lo = tl.zeros((), dtype=tl.int32)
        count_le = tl.zeros((), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Out + offs, mask=mask, other=2.0)
            count_lo += tl.sum(tl.where(v < mid, 1, 0).to(tl.int32), 0)
            count_le += tl.sum(tl.where(v <= mid, 1, 0).to(tl.int32), 0)
        # we want the value v where #less < half and #less >= N-half
        if count_lo < half and count_le >= N - half:
            hi = mid
        elif count_lo < half:
            lo = mid
        else:
            hi = mid
    result = (lo + hi) / 2
    tl.store(Result, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        result = torch.empty(1, device=x.device, dtype=x.dtype)
        _median_kernel[(1,)](out, result, n, BLOCK=BLOCK)
        return result.reshape(())
