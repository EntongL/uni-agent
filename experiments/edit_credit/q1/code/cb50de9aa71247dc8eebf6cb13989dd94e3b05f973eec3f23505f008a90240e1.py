import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    a = tl.abs(x)
    e = tl.exp(2.0 * a)
    y = (e - 1.0) / (e + 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _abs_tanh_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
