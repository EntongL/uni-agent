import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    absx = tl.abs(x)
    # smooth_l1 (reduction='mean', beta=1):
    #   loss_i = 0.5 * x^2 if |x| < 1 else |x| - 0.5
    loss = tl.where(absx < 1.0, 0.5 * x * x, absx - 0.5)
    tl.store(Out + offs, loss, mask=mask)


@triton.jit
def _mean_kernel(PerElem, Out, N, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        total += tl.load(PerElem + offs, mask=mask, other=0.0)
    tl.store(Out, tl.sum(total) / N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        per_elem = torch.empty_like(x)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _smooth_l1_kernel[grid](x, per_elem, n, BLOCK=BLOCK)
        _mean_kernel[(1,)](per_elem, out, n, BLOCK=BLOCK)
        return out
