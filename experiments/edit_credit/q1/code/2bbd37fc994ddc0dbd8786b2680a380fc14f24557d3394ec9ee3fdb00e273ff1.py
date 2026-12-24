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
def _select_one(Y, Res, N, Rank, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    lo_val = tl.full([1], -1.0, dtype=tl.float32)
    hi_val = tl.full([1], 1.0, dtype=tl.float32)
    for _ in range(0, ITERS):
        mid = (lo_val + hi_val) * 0.5
        cnt = tl.zeros([1], dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Y + offs, mask=mask, other=0.0)
            cnt += tl.sum((v <= mid).to(tl.int32))
        if cnt >= Rank:
            hi_val = mid
        else:
            lo_val = mid
    tl.store(Res + tl.arange(0, 1), hi_val)


@triton.jit
def _median_kernel(Y, Out, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    half = N // 2
    # a
    lo_val = tl.full([1], -1.0, dtype=tl.float32)
    hi_val = tl.full([1], 1.0, dtype=tl.float32)
    for _ in range(0, ITERS):
        mid = (lo_val + hi_val) * 0.5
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
    # b
    lo_val = tl.full([1], -1.0, dtype=tl.float32)
    hi_val = tl.full([1], 1.0, dtype=tl.float32)
    for _ in range(0, ITERS):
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
    tl.store(Out + tl.arange(0, 1), result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 8192
        grid = (triton.cdiv(N, BLOCK),)
        _tanh_kernel[grid](x, y, N, BLOCK=BLOCK)
        _median_kernel[(1,)](y, out, N, BLOCK=BLOCK, ITERS=50)
        return out
