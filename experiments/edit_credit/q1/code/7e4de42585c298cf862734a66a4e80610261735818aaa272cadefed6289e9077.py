import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(X, OUT, N, BLOCK: tl.constexpr):
    # Single kernel: compute tanh inline and find median via binary search.
    # Program 0 computes the median; all programs participate in tanh computation
    # by reading from X and applying tanh on the fly.
    n = N
    k_low = (n - 1) // 2
    k_high = n // 2

    lo = -1.0
    hi = 1.0
    for _ in range(30):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros((), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=0.0)
            v = tl.math.tanh(x)
            cnt += tl.sum(tl.where(v <= mid, 1, 0).to(tl.int32))
        if cnt >= (k_low + 1):
            hi = mid
        else:
            lo = mid
    val_low = hi

    lo = -1.0
    hi = 1.0
    for _ in range(30):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros((), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=0.0)
            v = tl.math.tanh(x)
            cnt += tl.sum(tl.where(v <= mid, 1, 0).to(tl.int32))
        if cnt >= (k_high + 1):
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
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _tanh_median_kernel[(1,)](x, out, n, BLOCK=4096, num_warps=8)
        return out
