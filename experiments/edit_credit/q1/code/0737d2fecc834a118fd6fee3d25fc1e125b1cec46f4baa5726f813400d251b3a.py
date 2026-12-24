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
def _median_pass1(Val, MinMax, N, BLOCK: tl.constexpr):
    # Find global min and max using atomics
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    data = tl.load(Val + offs, mask=mask, other=0.0)
    local_min = tl.min(data)
    local_max = tl.max(data)
    tl.atomic_min(MinMax + 0, local_min)
    tl.atomic_max(MinMax + 1, local_max)


@triton.jit
def _median_pass2(Val, MinMax, Out, N, BLOCK: tl.constexpr):
    # Single program: binary search for median using smaller chunks
    vmin = tl.load(MinMax + 0)
    vmax = tl.load(MinMax + 1)
    a = vmin
    b = vmax
    target = N // 2

    # 20 iterations of binary search
    # Each iteration: count elements < mid by loading in chunks of BLOCK
    num_chunks = tl.cdiv(N, BLOCK)
    for _ in range(0, 20):
        mid = (a + b) / 2
        cnt = tl.zeros((1,), dtype=tl.int32)
        for c in range(0, num_chunks):
            offs = c * BLOCK + tl.arange(0, BLOCK)
            mask = offs < N
            data = tl.load(Val + offs, mask=mask, other=1e30)
            cnt += tl.sum((data < mid).to(tl.int32))
        if cnt < target:
            a = mid
        else:
            b = mid

    # Now find exact median value in [a, b]
    # Load elements in [a, b] and find the right one(s)
    cmin = 1e30
    cmax = -1e30
    for c in range(0, num_chunks):
        offs = c * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        data = tl.load(Val + offs, mask=mask, other=1e30)
        in_range = (data >= a) & (data <= b) & mask
        if tl.sum(in_range.to(tl.int32)) > 0:
            cmin = tl.minimum(cmin, tl.min(tl.where(in_range, data, 1e30)))
            cmax = tl.maximum(cmax, tl.max(tl.where(in_range, data, -1e30)))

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
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_T = 4096
        grid_t = (triton.cdiv(n, BLOCK_T),)
        _tanh_kernel[grid_t](x, out, n, BLOCK=BLOCK_T)

        minmax = torch.zeros(2, device=x.device, dtype=x.dtype)
        minmax[0] = 1e30
        minmax[1] = -1e30
        BLOCK_M = 4096
        grid_m = (triton.cdiv(n, BLOCK_M),)
        _median_pass1[grid_m](out, minmax, n, BLOCK=BLOCK_M)

        result = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_S = 4096
        _median_pass2[(1,)](out, minmax, result, n, BLOCK=BLOCK_S)
        return result
