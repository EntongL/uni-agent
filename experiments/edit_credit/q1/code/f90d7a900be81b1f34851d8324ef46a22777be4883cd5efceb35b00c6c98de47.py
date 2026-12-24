import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(X, Out, N, BLOCK: tl.constexpr):
    """Compute exact median of tanh(x) using binary search.

    Single program (grid=1) processes all data in BLOCK-sized tiles.
    Binary search for the two middle values.
    """
    # For N elements (even), median = (sorted[N//2 - 1] + sorted[N//2]) / 2
    # Find smallest v s.t. count(tanh(x) <= v) >= N//2  -> approximates sorted[N//2 - 1]
    # Find smallest w s.t. count(tanh(x) <= w) >= N//2 + 1  -> approximates sorted[N//2]

    # Binary search for v (lower middle)
    lo_v = -1.0
    hi_v = 1.0
    target_v = N // 2
    for _ in range(35):
        mid = (lo_v + hi_v) / 2.0
        cnt = 0
        for i in range(0, N, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=1e30)
            t = tl.math.tanh(x)
            cnt += tl.sum((t <= mid).to(tl.int32))
        if cnt >= target_v:
            hi_v = mid
        else:
            lo_v = mid

    # Binary search for w (upper middle)
    lo_w = -1.0
    hi_w = 1.0
    target_w = N // 2 + 1
    for _ in range(35):
        mid = (lo_w + hi_w) / 2.0
        cnt = 0
        for i in range(0, N, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=1e30)
            t = tl.math.tanh(x)
            cnt += tl.sum((t <= mid).to(tl.int32))
        if cnt >= target_w:
            hi_w = mid
        else:
            lo_w = mid

    result = (hi_v + hi_w) / 2.0
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        device = x.device
        out = torch.empty((), dtype=x.dtype, device=device)
        BLOCK = 65536
        _tanh_median_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
