import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_sigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.logical_not: True where x == 0
    is_zero = (x == 0.0)
    # F.sigmoid of the boolean: sigmoid(1)=~0.7311, sigmoid(0)=0.5
    out = tl.where(is_zero, 0.7310586084238888, 0.5)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _logical_not_sigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
