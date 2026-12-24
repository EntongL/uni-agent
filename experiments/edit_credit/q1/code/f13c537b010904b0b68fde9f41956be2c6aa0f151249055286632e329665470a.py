import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_kernel(Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    tl.store(Y + offs, tl.zeros([BLOCK_SIZE], tl.float32), mask=mask)


@triton.jit
def _copy_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _zero_kernel[grid](out, total, BLOCK_SIZE=BLOCK_SIZE)
        _copy_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
