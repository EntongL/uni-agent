import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_softplus_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0)
    # logical_not: 0 -> 1, nonzero -> 0
    neg = tl.where(x == 0, 1, 0).to(tl.float32)
    # softplus: log(1 + exp(x)), numerically stable
    result = tl.log(1.0 + tl.exp(neg))
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _logical_not_softplus_kernel[grid](x, out, n, BLOCK=block)
        return out
