import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    norm = tl.sqrt(tl.sum(x * x))
    y = x / norm
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = torch.squeeze(x)
        out = torch.empty_like(x)
        n = x.numel()
        block = triton.next_power_of_2(n)
        _normalize_kernel[(1,)](x, out, n, BLOCK=block)
        return out
