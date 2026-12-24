import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _median_large_kernel(vals_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Find median of N tanh outputs (values in [-1, 1]) via value bisection.
    lo = -1.0
    hi = 1.0
    target = (N + 1) // 2
    for _ in range(40):
        mid = (lo + hi) * 0.5
        cnt = 0
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(vals_ptr + offs, mask=mask, other=2.0)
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
        y = torch.empty_like(x)
        BLOCK_T = 1024
        grid = (triton.cdiv(N, BLOCK_T),)
        _tanh_kernel[grid](x, y, N, BLOCK=BLOCK_T)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _median_large_kernel[(1,)](y, out, N, BLOCK=1024)
        return out
