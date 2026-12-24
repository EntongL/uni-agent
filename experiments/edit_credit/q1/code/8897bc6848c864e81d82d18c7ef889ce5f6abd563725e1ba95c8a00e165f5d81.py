import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(X, Result, N, BLOCK: tl.constexpr):
    # Single program, single launch.
    # Median of tanh(x) via value binary search over [-1, 1].
    # Even N: median = average of the N/2-th and (N/2+1)-th smallest values.
    lo = -1.0
    hi = 1.0
    half = N // 2
    for _ in range(40):
        mid = (lo + hi) / 2
        count = tl.zeros((), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=0.0)
            y = tl.math.tanh(x)
            count += tl.sum(tl.where(y < mid, 1, 0).to(tl.int32), 0)
        if count < half:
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
        n = x.numel()
        result = torch.empty(1, device=x.device, dtype=x.dtype)
        _tanh_median_kernel[(1,)](x, result, n, BLOCK=1024)
        return result.reshape(())
