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
def _count_kernel(Y, Counter, N, Mid, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(Y + offs, mask=mask, other=0.0)
    m = tl.load(Mid + tl.arange(0, 1))
    c = tl.sum((v <= m).to(tl.int32))
    tl.atomic_add(Counter + tl.arange(0, 1), c)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 4096
        grid = (triton.cdiv(N, BLOCK),)
        _tanh_kernel[grid](x, y, N, BLOCK=BLOCK)

        dev = x.device
        half = N // 2
        lo = torch.full((1,), -1.0, device=dev, dtype=torch.float32)
        hi = torch.full((1,), 1.0, device=dev, dtype=torch.float32)

        def select(rank):
            lo_v = -1.0
            hi_v = 1.0
            for _ in range(60):
                mid = (lo_v + hi_v) * 0.5
                mid_t = torch.full((1,), mid, device=dev, dtype=torch.float32)
                counter = torch.zeros(1, device=dev, dtype=torch.int32)
                _count_kernel[grid](y, counter, N, mid_t, BLOCK=BLOCK)
                cnt = int(counter.cpu().item())
                if cnt >= rank:
                    hi_v = mid
                else:
                    lo_v = mid
            return hi_v

        a = select(half)
        b = select(half + 1)
        result = (a + b) * 0.5
        out.fill_(result)
        return out
