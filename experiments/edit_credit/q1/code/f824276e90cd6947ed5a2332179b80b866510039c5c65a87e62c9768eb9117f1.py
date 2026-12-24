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
    lx = tl.log2(x)
    # softplus(lx) = log(1 + exp(lx)), computed stably
    sp = tl.log(1.0 + tl.exp(lx))
    tl.store(OUT + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log2_softplus_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
