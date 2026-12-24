import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh
    e = tl.exp(2.0 * x)
    tanh_x = (e - 1.0) / (e + 1.0)
    # silu(t) = t / (1 + exp(-t))
    silu_t = tanh_x / (1.0 + tl.exp(-tanh_x))
    tl.store(Y + offs, silu_t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_tanh_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
