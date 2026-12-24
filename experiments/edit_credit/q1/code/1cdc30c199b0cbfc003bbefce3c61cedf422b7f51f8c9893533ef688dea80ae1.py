import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_mul_kernel(X, OUT, multiplier, N_TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_TOTAL
    x = tl.load(X + offs, mask=mask)
    # softplus(x) = log(1 + exp(x))
    ex = tl.exp(x)
    sp = tl.log(1.0 + ex)
    res = sp * multiplier
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        N_TOTAL = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N_TOTAL, BLOCK_SIZE),)
        _softplus_mul_kernel[grid](x, out, self.multiplier, N_TOTAL, BLOCK_SIZE=BLOCK_SIZE)
        return out
