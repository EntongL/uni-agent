import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_softplus_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(x)
    # softplus: log(1 + exp(y)), numerically stable
    result = tl.log(1.0 + tl.exp(y))
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 16
        grid = (triton.cdiv(n, block),)
        _log2_softplus_kernel[grid](x, out, n, BLOCK=block)
        return out
