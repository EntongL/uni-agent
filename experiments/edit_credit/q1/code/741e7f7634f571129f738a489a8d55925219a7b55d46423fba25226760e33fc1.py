import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_softplus_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * 2.0
    # softplus(y) = log(1 + exp(y)); stable form to avoid overflow
    out = tl.where(y > 20.0, y, tl.log(1.0 + tl.exp(y)))
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mul_softplus_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
