import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_leaky_relu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    nx = -x
    # LeakyReLU default negative_slope=0.01
    out = tl.where(nx > 0, nx, nx * 0.01)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _neg_leaky_relu_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
