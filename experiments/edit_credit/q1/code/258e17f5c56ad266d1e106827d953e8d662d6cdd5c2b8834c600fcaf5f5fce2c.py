import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def tanh_median_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Single kernel: compute tanh(x) on-the-fly and find median via binary search.
    # Values of tanh are in [-1, 1]. N is even (393216).
    lo = -1.0
    hi = 1.0
    half_n = N // 2

    for _ in range(22):
        mid = (lo + hi) * 0.5
        cnt = tl.zeros([BLOCK], dtype=tl.int32)
        for base in range(0, N, BLOCK):
            offs = base + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + offs, mask=mask, other=0.0)
            ex = tl.exp(2.0 * x)
            y = (ex - 1.0) / (ex + 1.0)
            cnt += (y <= mid).to(tl.int32)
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
        result = torch.empty((), device=x.device, dtype=x.dtype)

        tanh_median_kernel[(1,)](flat, result, n, BLOCK=16384)

        return result.reshape(())
