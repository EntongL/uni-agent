import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(X, Y, W, B, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    w = tl.load(W)
    b = tl.load(B)
    d = x - y
    loss = d * d
    res = b + w * loss
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        out = torch.empty_like(input)
        n = input.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mse_addcmul_kernel[grid](input, target, weight, bias, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
