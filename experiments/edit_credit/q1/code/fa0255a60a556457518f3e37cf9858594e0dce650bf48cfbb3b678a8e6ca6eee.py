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
    # find median of N values (N even -> average of two middle)
    # gather all values into a block and use sort-free selection via histogram is hard;
    # instead load in chunks and track using a large buffer then sort with tl.sort
    total = tl.zeros((BLOCK,), dtype=Val.dtype.element_ty)
    # We'll load the whole array assuming N <= BLOCK
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(Val + offs, mask=mask, other=float('inf'))
    sorted_vals = tl.sort(vals)
    half = N // 2
    # even N: average of elements at half-1 and half
    lo = tl.load(Val + 0)  # placeholder to keep dtype
    # extract specific elements
    idx_lo = half - 1
    idx_hi = half
    # use sum with one-hot selection
    sel_lo = (tl.arange(0, BLOCK) == idx_lo).to(sorted_vals.dtype)
    sel_hi = (tl.arange(0, BLOCK) == idx_hi).to(sorted_vals.dtype)
    a = tl.sum(sorted_vals * sel_lo)
    b = tl.sum(sorted_vals * sel_hi)
    if N % 2 == 0:
        result = (a + b) / 2
    else:
        result = a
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
