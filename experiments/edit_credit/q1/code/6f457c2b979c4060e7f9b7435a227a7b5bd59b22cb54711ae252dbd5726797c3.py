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
def _median_kernel(Out, N, BLOCK: tl.constexpr):
    # find median of the whole tensor via iterative min-removal is expensive;
    # instead use a selection approach: load all, use sort via repeated min.
    # For correctness use a simple approach: find the median value by
    # counting. We do a binary search on value using histogram-free method:
    # repeatedly find min and track. Simpler: use tl.sort if available.
    # We'll gather all values into one program (N is small enough: 128*3*32*32=393216)
    # That's too big for one block. Use a two-pass selection.
    # Approach: median of even count = average of two middle values.
    # We compute via repeated argmin removal is O(n^2). Instead use a
    # parallel selection: binary search the value range.
    lo = tl.min(tl.load(Out + tl.arange(0, BLOCK)), 0)
    hi = tl.max(tl.load(Out + tl.arange(0, BLOCK)), 0)
    # Actually load full range properly
    # tanh output in [-1, 1]
    lo = -1.0
    hi = 1.0
    target = (N + 1) // 2  # 1-indexed position of lower median
    for _ in range(64):
        mid = (lo + hi) / 2
        count = tl.zeros((), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Out + offs, mask=mask, other=2.0)
            count += tl.sum(tl.where(v < mid, 1, 0).to(tl.int32), 0)
        if count < target:
            lo = mid
        else:
            hi = mid
    result = (lo + hi) / 2
    tl.store(Out, result)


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
        _median_kernel[(1,)](out, n, BLOCK=1024)
        return out[0:1].reshape(())
