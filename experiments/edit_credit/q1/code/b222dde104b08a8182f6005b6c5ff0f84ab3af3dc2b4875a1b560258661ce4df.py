import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, Y, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (W * W)
    x = tl.load(X + offs, mask=mask)
    y = tl.cos(x) + (offs // W).to(x.dtype)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape=None):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn((1, 32, 32)))])

    def forward(self, x):
        W = x.shape[-1]
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(x.numel(), BLOCK_SIZE),)
        _cos_bias_kernel[grid](x, out, W, BLOCK_SIZE)
        return out
