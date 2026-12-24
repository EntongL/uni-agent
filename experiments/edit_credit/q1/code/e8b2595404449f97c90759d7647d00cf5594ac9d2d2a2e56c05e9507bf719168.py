import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_softplus_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # y = log2(x)
    y = tl.log2(x)
    # softplus(y) = log(1 + exp(y)); numerically stable branch form:
    #   y > 0  -> y - log1p(exp(-y))
    #   y <= 0 -> log1p(exp(y))
    pos = tl.maximum(y, 0.0)
    out = pos - tl.log1p(-tl.exp(-pos))
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log2_softplus_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
