import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_softplus_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # log2(x) = ln(x) / ln(2)
    lx = tl.log(x) * 1.4426950408889634
    # softplus(lx) = ln(1 + exp(lx))
    y = tl.log(1.0 + tl.exp(lx))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log2_softplus_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
