import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    xr = tl.maximum(x, 0.0)
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1), z = max(x,0) >= 0
    e = tl.exp(2.0 * xr)
    y = (e - 1.0) / (e + 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_tanh_kernel[grid](x, y, total, BLOCK_SIZE=BLOCK_SIZE)
        return y
