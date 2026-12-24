import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_store(X, Temp, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, N, BLOCK * num_progs):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        ex = tl.exp(2.0 * x)
        y = (ex - 1.0) / (ex + 1.0)
        tl.store(Temp + offs, y, mask=mask)


@triton.jit
def _find_median(Temp, Out, N, BLOCK: tl.constexpr):
    lo = -1.0
    hi = 1.0
    half_n = N // 2

    for _ in range(25):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros([BLOCK], dtype=tl.int32)
        for base in range(0, N, BLOCK):
            offs = base + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(Temp + offs, mask=mask, other=2.0)
            cnt += (v <= mid).to(tl.int32)
        total_le = tl.sum(cnt)
        if total_le >= half_n:
            hi = mid
        else:
            lo = mid

    result = (lo + hi) * 0.5
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        flat = x.reshape(-1)
        n = flat.numel()
        temp = torch.empty(n, device=x.device, dtype=x.dtype)
        result = torch.empty((), device=x.device, dtype=x.dtype)

        _tanh_store[(256,)](flat, temp, n, BLOCK=4096)
        _find_median[(1,)](temp, result, n, BLOCK=4096)

        return result.reshape(())
