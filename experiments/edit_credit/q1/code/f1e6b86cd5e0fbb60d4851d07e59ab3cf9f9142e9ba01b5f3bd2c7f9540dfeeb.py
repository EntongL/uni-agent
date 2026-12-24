import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    # tanh(e) = (exp(2e) - 1) / (exp(2e) + 1)
    e2 = tl.exp(2.0 * e)
    y = (e2 - 1.0) / (e2 + 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
