import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    # tanh via exp: tanh(x) = (1 - exp(-2x)) / (1 + exp(-2x))
    e = tl.exp(-2.0 * x)
    y = (1.0 - e) / (1.0 + e)
    tl.store(Y + offsets, y, mask=mask)


@triton.jit
def _median_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Single program: load all values, compute median (mean of two middle for even N)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), float('-inf'), dtype=X.dtype.element_ty)
    start = 0
    while start < N:
        mask = (start + offs) < N
        vals = tl.load(X + start + offs, mask=mask, other=float('-inf'))
        acc = tl.where(mask, vals, acc)
        start += BLOCK_SIZE
    # sort acc
    acc_sorted = tl.sort(acc)
    # median
    half = N // 2
    idx = tl.arange(0, BLOCK_SIZE)
    if N % 2 == 0:
        m1 = tl.sum(tl.where(idx == (half - 1), acc_sorted, 0.0))
        m2 = tl.sum(tl.where(idx == half, acc_sorted, 0.0))
        med = (m1 + m2) * 0.5
    else:
        med = tl.sum(tl.where(idx == half, acc_sorted, 0.0))
    tl.store(OUT, med)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        y = torch.empty_like(x_flat)
        out = torch.empty((), device=x.device, dtype=x.dtype)

        BLOCK_T = 1024
        grid = (triton.cdiv(N, BLOCK_T),)
        _tanh_kernel[grid](x_flat, y, N, BLOCK_SIZE=BLOCK_T)

        # median kernel: single program
        BM = max(1024, triton.next_power_of_2(N))
        _median_kernel[(1,)](y, out, N, BLOCK_SIZE=BM)

        return out
