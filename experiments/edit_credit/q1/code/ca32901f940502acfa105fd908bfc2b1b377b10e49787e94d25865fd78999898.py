import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_mul_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    ex = tl.exp(2.0 * x)
    y = (ex - 1.0) / (ex + 1.0)
    y = y * 2.0
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_mul_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
