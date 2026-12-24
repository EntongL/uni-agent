import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    v = tl.cos(tl.log(1.0 + x))
    tl.store(Y + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return y
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log1p_cos_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
