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
def _median_kernel(Val, Out, N, BLOCK: tl.constexpr):
    # Load all values (N <= BLOCK)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    data = tl.load(Val + offs, mask=mask, other=1e30)

    # 20 iterations of binary search for the median
    # Range is [-1, 1] for tanh, 20 bits gives precision ~1.9e-6
    # Then refine with exact value lookup
    a = -1.0
    b = 1.0
    target = N // 2  # for even N, this is the upper median rank (0-indexed)

    for _ in range(0, 20):
        mid = (a + b) / 2
        cnt = tl.sum((data < mid).to(tl.int32))
        if cnt < target:
            a = mid
        else:
            b = mid

    # Now a <= median <= b, with b - a ~ 1.9e-6
    # Find exact values in [a, b]
    in_range = (data >= a) & (data <= b) & mask
    # For even N: median = avg of elements at rank N/2-1 and N/2
    # For odd N: median = element at rank N//2
    # Count elements strictly below a
    below_a = tl.sum((data < a).to(tl.int32))
    # Elements in [a, b] that are actual data
    # The median element(s) are among those in_range
    # Since range is tiny, there should be 1 or 2 distinct values
    # Use min and max of in_range elements
    candidates = tl.where(in_range, data, 1e30)
    cmin = tl.min(candidates)
    cmax = tl.max(tl.where(in_range, data, -1e30))

    if N % 2 == 0:
        result = (cmin + cmax) / 2
    else:
        result = cmin
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_T = 1024
        grid_t = (triton.cdiv(n, BLOCK_T),)
        _tanh_kernel[grid_t](x, out, n, BLOCK=BLOCK_T)
        result = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_M = 131072
        _median_kernel[(1,)](out, result, n, BLOCK=BLOCK_M)
        return result
