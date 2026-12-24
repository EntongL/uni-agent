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
def _count_kernel(Y, Counter, N, State, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lo = tl.load(State + 0)
    hi = tl.load(State + 1)
    mid = (lo + hi) * 0.5
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(Y + offs, mask=mask, other=0.0)
    c = tl.sum((v <= mid).to(tl.int32))
    tl.atomic_add(Counter + tl.arange(0, 1), c)


@triton.jit
def _step_kernel(State, Counter, Rank):
    lo = tl.load(State + 0)
    hi = tl.load(State + 1)
    mid = (lo + hi) * 0.5
    cnt = tl.load(Counter + 0)
    if cnt >= Rank:
        hi = mid
    else:
        lo = mid
    tl.store(State + 0, lo)
    tl.store(State + 1, hi)


@triton.jit
def _finalize_kernel(Out, StateA, StateB):
    a = tl.load(StateA + 1)
    b = tl.load(StateB + 1)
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
        dev = x.device
        BLOCK = 4096
        grid = (triton.cdiv(N, BLOCK),)
        _tanh_kernel[grid](x, y, N, BLOCK=BLOCK)

        half = N // 2
        ITERS = 60
        stateA = torch.empty(2, device=dev, dtype=torch.float32)
        stateB = torch.empty(2, device=dev, dtype=torch.float32)
        _init_state[(1,)](stateA)
        _init_state[(1,)](stateB)
        counter = torch.empty(1, device=dev, dtype=torch.int32)
        for _ in range(ITERS):
            counter.zero_()
            _count_kernel[grid](y, counter, N, stateA, BLOCK=BLOCK)
            _step_kernel[(1,)](stateA, counter, half)
        for _ in range(ITERS):
            counter.zero_()
            _count_kernel[grid](y, counter, N, stateB, BLOCK=BLOCK)
            _step_kernel[(1,)](stateB, counter, half + 1)
        _finalize_kernel[(1,)](out, stateA, stateB)
        return out


@triton.jit
def _init_state(State):
    tl.store(State + 0, -1.0)
    tl.store(State + 1, 1.0)
