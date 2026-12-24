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
def _mean_kernel(PerBlock, Out, NUM, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, NUM, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < NUM
        acc += tl.load(PerBlock + offs, mask=mask, other=0.0)
    total = tl.sum(acc)
    tl.store(Out, total / NUM)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        per_block = torch.empty(grid[0], device=x.device, dtype=x.dtype)
        _smooth_l1_kernel[grid](x, per_block, n, BLOCK=BLOCK)
        _mean_kernel[(1,)](per_block, out, grid[0], BLOCK=256)
        return out
