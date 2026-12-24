import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_add_kernel(X, Y, M, N, ADD, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // N
    col = offs % N
    mask = offs < (M * N)
    x = tl.load(X + offs, mask=mask)
    x = x + ADD
    keep = (col >= row) & mask
    y = tl.where(keep, x, 0.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, addition_value):
        super().__init__()
        self.addition_value = addition_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _triu_add_kernel[grid](x, y, M, N, self.addition_value, BLOCK_SIZE=BLOCK_SIZE)
        return y
