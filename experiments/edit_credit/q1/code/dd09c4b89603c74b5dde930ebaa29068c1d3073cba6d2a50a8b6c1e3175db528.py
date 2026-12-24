import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_median_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single program: compute median of tanh(x) over all N elements.
    # tanh outputs are in [-1, 1]; use value bisection.
    lo = -1.0
    hi = 1.0
    target = (N + 1) // 2
    for _ in range(40):
        mid = (lo + hi) * 0.5
        cnt = 0
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.math.tanh(tl.load(x_ptr + offs, mask=mask, other=0.0))
            cnt += tl.sum(tl.where(v <= mid, 1, 0).to(tl.int32))
        if cnt >= target:
            hi = mid
        else:
            lo = mid
    med = (lo + hi) * 0.5
    tl.store(out_ptr, med)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _tanh_median_kernel[(1,)](x, out, N, BLOCK=1024)
        return out
