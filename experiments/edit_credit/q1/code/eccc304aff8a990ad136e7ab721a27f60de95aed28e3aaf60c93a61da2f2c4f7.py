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


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        per_elem = torch.empty_like(x)
        _smooth_l1_kernel[grid](x, per_elem, n, BLOCK=BLOCK)
        return per_elem.sum() / n
