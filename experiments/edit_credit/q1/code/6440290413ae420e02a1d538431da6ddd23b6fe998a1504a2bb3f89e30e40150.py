import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_multiply_kernel(X, Out, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < tl.num_programs(0)
    x = tl.load(X + offs, mask=mask, other=0.0)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    tl.store(Out + offs, s * multiplier, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _sign_multiply_kernel[grid](
            x, out, self.multiplier,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=1,
        )
        return out
